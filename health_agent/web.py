"""FastAPI demo adapter. Run from the project checkout with python -m health_agent.web."""

import argparse
import asyncio
import json
import logging
import os
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4
from weakref import WeakValueDictionary
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .domain import INTENT_LABELS, BusinessIntent, Metric
from .ds_sandbox import PythonSandbox
from .evidence import EvidenceResearch
from .evidence_sources import EvidenceSources, SourceUnavailable
from .knowledge import KnowledgeBase
from .live_skills import LearningConflict, LiveSkills, SkillLedger
from .measurements import MeasurementReader
from .mlx_intent import MlxIntent
from .model import DeepSeekWorkflow, IntentModel, Ollama, ToolModel, WorkflowModel
from .orchestrator import Orchestrator, RunProgress
from .presentation import turn_details
from .qibu import ActionConflict, QibuAgent, QibuTools
from .qibu_memory import MemoryConflict, QibuMemory
from .reranker import LocalReranker, Reranker
from .skills import SkillRegistry
from .store import Store

_PROJECT = Path(__file__).resolve().parent.parent
_SAMPLES = Path(__file__).with_name("web_samples")
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class WebConfig:
    project: Path = _PROJECT
    frontend: Path | None = None
    model: WorkflowModel | None = None
    tool_model: ToolModel | None = None
    online_evidence: bool = False
    skills: SkillRegistry | None = None
    evolution_root: Path | None = None
    evidence_archive: Path | None = None
    qibu_dir: Path | None = None
    qibu_home: bool = False
    qibu_seed_db: Path | None = None
    qibu_today: date | None = None
    evidence_kb: Path | None = None
    reranker: Reranker | None = None
    rag_trace_file: Path | None = None
    intent_model: IntentModel | None = None
    skill_model: WorkflowModel | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    message: str = Field(min_length=1, max_length=1200)

    @field_validator("message")
    @classmethod
    def trim_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("请输入一个问题。")
        return value.strip()


class QibuChatRequest(ChatRequest):
    turn_id: UUID | None = None


class LearningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    operation: Literal["pause", "resume", "rollback", "enable_ai", "disable_ai"]
    version: int = Field(ge=0, strict=True)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    turn_id: UUID
    correction: str = Field(min_length=1, max_length=160)


class RepairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    turn_id: UUID
    metric: str = Field(min_length=1, max_length=32)


class QibuActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    action_id: UUID
    operation: Literal["confirm", "complete", "undo", "remove"]
    day: date | None = None


class QibuMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    operation: Literal["confirm", "decline", "forget"]
    draft_id: UUID | None = None


class LocalEvidenceOnly:
    web_key = ""

    def pubmed(self, query: str):
        raise SourceUnavailable("在线检索未启用")

    medlineplus = pubmed

    def data_commons(self, query: str, entity: str, place: str):
        raise SourceUnavailable("在线检索未启用")


def _read_sample(name: str) -> dict:
    return json.loads((_SAMPLES / name).read_text(encoding="utf-8"))


class DemoRuntime:
    def __init__(self, config: WebConfig, directory: Path):
        self.config = config
        self.directory = directory
        self.seed = directory / "seed.sqlite3"
        examples = config.project / "examples"
        if config.qibu_seed_db is not None:
            seed = Path(config.qibu_seed_db)
            if not seed.is_file():
                raise ValueError(f"找不到栖步数据文件：{seed}")
            with closing(sqlite3.connect(seed)) as source, closing(sqlite3.connect(self.seed)) as target:
                source.backup(target)
            self.seed.chmod(0o600)
            with closing(Store(self.seed)) as store:
                self.days = store.db.execute("""
                    SELECT COUNT(*) FROM (
                        SELECT day FROM daily UNION SELECT day FROM wearable_metrics
                    )
                """).fetchone()[0]
                last = store.db.execute("""
                    SELECT MAX(day) FROM (
                        SELECT day FROM daily UNION ALL SELECT day FROM wearable_metrics
                    )
                """).fetchone()[0]
                self.as_of = date.fromisoformat(last) if last else None
        else:
            with closing(Store(self.seed)) as store:
                self.days = store.import_csv(
                    examples / "google_pha" / "summary.csv",
                    source="Google PHA 合成样例", device="合成数据", timezone="Asia/Shanghai",
                )
                self.as_of = store.last_observation(Metric.SLEEP, date.max)
        if self.as_of is None:
            raise ValueError("数据里没有可用于相对日期的睡眠或可穿戴记录。")
        self.sessions: dict[UUID, Lock] = {}
        self.qibu_sessions: WeakValueDictionary[UUID, Lock] = WeakValueDictionary()
        self.sessions_lock = Lock()
        self.qibu_dir = config.qibu_dir or directory / "qibu"
        self.qibu_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.memory = QibuMemory(self.qibu_dir)
        self.skills = config.skills or SkillRegistry()
        self.knowledge = KnowledgeBase(config.evidence_kb or directory / "evidence.sqlite3",
                                       reranker=config.reranker)
        if config.evidence_kb is None:
            self.knowledge.import_jsonl(examples / "evidence_kb.jsonl")
        elif not self.knowledge.path.is_file():
            raise ValueError("找不到证据索引，请先用 kb-import 建库。")
        self.rag_trace_lock = Lock()
        self.sources = EvidenceSources.from_environment() if config.online_evidence else LocalEvidenceOnly()
        self.replay = _read_sample("joint.json")
        self.evolution_lock = Lock()

    @contextmanager
    def session_store(self, session: UUID, *, qibu: bool = False):
        directory = self.qibu_dir if qibu else self.directory
        sessions = self.qibu_sessions if qibu else self.sessions
        database = directory / f"{session}.sqlite3"
        with self.sessions_lock:
            lock = sessions.get(session)
            if lock is None:
                if len(sessions) >= 64:
                    raise HTTPException(429, "演示会话已达上限。")
                if not database.exists():
                    shutil.copyfile(self.seed, database)
                    database.chmod(0o600)
                lock = Lock()
                sessions[session] = lock
        with lock, closing(Store(database)) as store:
            yield store

    def research(self, *, channel: str, request_id: str) -> EvidenceResearch:
        path = self.config.rag_trace_file
        trace = None
        if path is not None:
            def trace(record: dict) -> None:
                entry = {"at": datetime.now(ZoneInfo("UTC")).isoformat(), "channel": channel,
                         "request_id": request_id, **record}
                try:
                    with self.rag_trace_lock:
                        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                        with os.fdopen(fd, "a", encoding="utf-8") as file:
                            if os.name == "posix":
                                os.fchmod(file.fileno(), 0o600)
                            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                except OSError:
                    _LOGGER.warning("无法写入本地 RAG 调试记录")
        return EvidenceResearch(self.sources, self.config.model, self.knowledge, trace=trace)

    def core(self, store: Store, evidence: EvidenceResearch | None = None, skills: SkillRegistry | None = None) -> Orchestrator:
        model = self.config.model
        return Orchestrator(
            store, workflow_model=model, ds_model=model, tool_model=self.config.tool_model,
            intent_model=self.config.intent_model,
            evidence=evidence or EvidenceResearch(self.sources, model, self.knowledge),
            coach_loop=True, skills=skills or self.skills,
        )

    def chat(self, session: UUID, message: str, on_progress: Callable[[RunProgress], None] | None = None) -> dict:
        with self.session_store(session) as store:
            agent = self.core(store, self.research(channel="workbench", request_id=str(uuid4())))
            turn = agent.run(message, str(session), self.as_of, on_progress=on_progress)
            return {"mode": "live", "question": message, "reply": turn.reply,
                    "details": turn_details(turn, include_code=False)}


def create_app(config: WebConfig = WebConfig()) -> FastAPI:
    consumer = config.project / "user-web" / "dist"
    frontend = config.frontend or config.project / "web" / "dist"
    if config.evidence_archive and not config.evolution_root:
        raise ValueError("公开自进化需指定单独的 --evolution-root。")
    if config.evolution_root and any(config.evolution_root.resolve().is_relative_to(d.resolve())
                                     for d in (consumer, frontend)):
        raise ValueError("自进化输出目录必须放在静态网页目录之外。")
    if config.rag_trace_file is not None:
        trace_path = config.rag_trace_file.resolve()
        if any(trace_path.is_relative_to(directory.resolve()) for directory in (consumer, frontend)):
            raise ValueError("RAG 调试文件必须放在静态网页目录之外。")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with TemporaryDirectory(prefix="personal-health-demo-") as directory:
            app.state.demo = DemoRuntime(config, Path(directory))
            yield

    app = FastAPI(title="PersonalHealthAgent Demo", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def qibu_device(request: Request, call_next):
        if not request.url.path.startswith("/api/qibu/"):
            return await call_next(request)
        memories = app.state.demo.memory
        owner, cookie = memories.identify(request.cookies.get(memories.cookie_name, ""))
        request.state.qibu_owner = owner
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        if cookie is not None:
            response.set_cookie(memories.cookie_name, cookie, max_age=365 * 86400, httponly=True,
                                secure=request.url.scheme == "https", samesite="lax", path="/api/qibu/")
        return response

    @app.get("/api/demo")
    def overview():
        demo = app.state.demo
        examples = config.intent_model.examples if isinstance(config.intent_model, MlxIntent) else None
        return {
            "dataset": {"days": demo.days, "as_of": demo.as_of,
                        "synthetic": config.qibu_seed_db is None},
            "capabilities": {"joint_live": config.model is not None and PythonSandbox().available,
                             "model": config.model is not None, "online_evidence": config.online_evidence,
                             "intent_model": config.intent_model is not None,
                             "intent_examples": len(examples.rows) if examples else 0},
            "replay": demo.replay,
        }

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        return app.state.demo.chat(body.session_id, body.message)

    @app.post("/api/chat/stream")
    async def stream_chat(body: ChatRequest):
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()

        def push(event: RunProgress) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("progress", asdict(event)))

        async def produce() -> None:
            try:
                result = await run_in_threadpool(app.state.demo.chat, body.session_id, body.message, push)
                queue.put_nowait(("done", result))
            except HTTPException as error:
                queue.put_nowait(("error", {"detail": error.detail}))
            except Exception:
                _LOGGER.exception("Web demo turn failed")
                queue.put_nowait(("error", {"detail": "运行未完成，请重试。"}))
            finally:
                queue.put_nowait(("end", None))

        async def stream():
            producer = asyncio.create_task(produce())
            try:
                while True:
                    event, value = await queue.get()
                    if event == "end":
                        break
                    payload = json.dumps(jsonable_encoder(value), ensure_ascii=False)
                    yield f"event: {event}\ndata: {payload}\n\n"
            finally:
                await producer

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    def local_evolution(request: Request) -> bool:
        return (config.evolution_root is not None and request.client is not None
                and request.client.host in ("127.0.0.1", "::1")
                and request.url.hostname in ("localhost", "127.0.0.1", "::1"))

    @app.get("/api/evolution")
    def evolution(request: Request):
        source = config.evolution_root or config.project / ".skill-evolution"
        latest = source / "latest.json"
        try:
            if latest.is_file():
                if latest.is_symlink() or latest.stat().st_size > 512_000:
                    raise ValueError
                data = json.loads(latest.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("schema") != "skill-evolution/v2":
                    raise ValueError
            else:
                data = _read_sample("evolution.json")
        except (OSError, ValueError) as error:
            raise HTTPException(409, "自进化报告损坏或版本不匹配，请检查运行目录。") from error
        return dict(data, can_run=local_evolution(request),
                    run_dataset="public" if config.evidence_archive else "replay")

    @app.post("/api/evolution/run")
    def run_evolution(request: Request):
        # Only operator-configured paths. No chat data, model gateway or network
        # retrieval. Never replace the current server's in-memory skill registry.
        if (not local_evolution(request) or request.headers.get("X-Qibu-Evolution") != "run"
                or request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/")):
            raise HTTPException(403, "仅允许已配置输出目录的本机工作台发起进化。")
        from .skill_evolution import evolve_de
        runtime = app.state.demo
        if not runtime.evolution_lock.acquire(blocking=False):
            raise HTTPException(409, "本机已有自进化任务正在运行。")
        try:
            loader = None
            if config.evidence_archive:
                from experiments.skill_benchmark.adapter import load_trials

                def loader(split):
                    return load_trials(config.evidence_archive, split, config.evolution_root / "cache")
            evolve_de(None, SkillRegistry(), config.evolution_root, loader=loader)
            return evolution(request)
        except (ValueError, OSError) as error:
            _LOGGER.warning("本机进化失败，保留当前版本。", exc_info=True)
            raise HTTPException(409, "请核对本机评测文件和输出目录，公开版本需使用相同的公开集。") from error
        finally:
            runtime.evolution_lock.release()

    def today() -> date:
        return config.qibu_today or datetime.now(ZoneInfo("Asia/Shanghai")).date()

    def owned(request: Request, session: UUID, *, create: bool = True):
        runtime = app.state.demo
        owner = request.state.qibu_owner
        try:
            runtime.memory.bind(owner, session, create=create)
        except LookupError as error:
            raise HTTPException(404, str(error)) from error
        return runtime, owner

    @app.get("/api/qibu/conversations")
    def qibu_conversations(request: Request):
        return app.state.demo.memory.conversations(request.state.qibu_owner)

    @app.post("/api/qibu/conversations")
    def qibu_new_conversation(request: Request):
        session = uuid4()
        owned(request, session)
        return {"id": str(session)}

    @app.get("/api/qibu/session")
    def qibu_session(session_id: UUID, request: Request):
        runtime, owner = owned(request, session_id)
        day = today()
        with runtime.session_store(session_id, qibu=True) as store:
            tools = QibuTools(store)
            return {"as_of": runtime.as_of, "today": day, "model_configured": config.model is not None,
                    "intent_model_configured": config.intent_model is not None,
                    "intent_labels": INTENT_LABELS,
                    "actions": tools.actions(day), "history": tools.history(day, runtime.memory.draft_status(owner)),
                    "memory": runtime.memory.get(owner)}

    @app.get("/api/qibu/learning")
    def qibu_learning(session_id: UUID, request: Request):
        runtime, owner = owned(request, session_id, create=False)
        with runtime.session_store(session_id, qibu=True) as store, store.db:
            ledger = SkillLedger(store.db, runtime.memory, owner, config.skill_model)
            store.db.execute("BEGIN")
            return ledger.status()

    @app.post("/api/qibu/learning")
    def qibu_learning_change(body: LearningRequest, request: Request):
        runtime, owner = owned(request, body.session_id, create=False)
        with runtime.session_store(body.session_id, qibu=True) as store:
            ledger = SkillLedger(store.db, runtime.memory, owner, config.skill_model)
            try:
                return ledger.change(body.operation, body.version)
            except LearningConflict as error:
                raise HTTPException(409, str(error)) from error

    @app.post("/api/qibu/feedback")
    def qibu_feedback(body: FeedbackRequest, request: Request):
        runtime, owner = owned(request, body.session_id, create=False)
        with runtime.session_store(body.session_id, qibu=True) as store:
            QibuTools(store)
            ledger = SkillLedger(store.db, runtime.memory, owner, config.skill_model)
            learning = LiveSkills(ledger, runtime.skills, MeasurementReader(store), runtime.as_of)
            try:
                return learning.feedback(str(body.turn_id), body.correction.strip(), jsonable_encoder)
            except LearningConflict as error:
                raise HTTPException(409, str(error)) from error

    @app.post("/api/qibu/repair")
    def qibu_repair(body: RepairRequest, request: Request):
        runtime, owner = owned(request, body.session_id, create=False)
        with runtime.session_store(body.session_id, qibu=True) as store:
            QibuTools(store)
            ledger = SkillLedger(store.db, runtime.memory, owner, config.skill_model)
            learning = LiveSkills(ledger, runtime.skills, MeasurementReader(store), runtime.as_of)
            try:
                return learning.repair(str(body.turn_id), body.metric, jsonable_encoder)
            except LearningConflict as error:
                raise HTTPException(409, str(error)) from error

    @app.post("/api/qibu/chat")
    def qibu_chat(body: QibuChatRequest, request: Request):
        runtime, owner = owned(request, body.session_id)
        with runtime.session_store(body.session_id, qibu=True) as store:
            tools = QibuTools(store)
            day = today()
            turn_id = str(body.turn_id or uuid4())
            try:
                previous = tools.previous_reply(body.message, turn_id)
            except ActionConflict as error:
                raise HTTPException(409, str(error)) from error
            if previous is not None:
                result = tools.reply_state(previous, day, runtime.memory.draft_status(owner))
                return {**result, "pending_draft_id": tools.current_draft_id(day)}
            remembered = runtime.memory.get(owner)
            ledger = SkillLedger(store.db, runtime.memory, owner, config.skill_model)
            learning = LiveSkills(ledger, runtime.skills, MeasurementReader(store), runtime.as_of)
            evidence = runtime.research(channel="qibu", request_id=turn_id)
            if config.online_evidence:
                learning.install(evidence)
                evidence.observe_joint = lambda trace: learning.examine(trace, evidence.sources)
            agent = QibuAgent(tools, runtime.core(store, evidence, learning.skills), evidence, learning.skills,
                              (remembered or {}).get("minutes"), learning=learning)
            reply = agent.run(body.message, str(body.session_id), runtime.as_of, day)
            if reply.decision.intent is BusinessIntent.MEMORY:
                draft = runtime.memory.propose(owner, body.session_id, reply.decision.minutes)
                reply = replace(reply, memory_draft=draft)
            result = jsonable_encoder(reply)
            learning.observe(body.message, reply, result, turn_id)
            try:
                with ledger.write() if learning.failure or learning.rule else store.db:
                    learning.save(turn_id, result)
                    tools.record(body.message, result, turn_id)
            except LearningConflict as error:
                result.pop("repair", None)
                result.pop("feedback", None)
                result["learning_note"] = str(error)
                tools.record(body.message, result, turn_id)
            runtime.memory.touch(owner, body.session_id, body.message)
            return {**result, "pending_draft_id": tools.current_draft_id(day)}

    @app.post("/api/qibu/actions")
    def qibu_action(body: QibuActionRequest, request: Request):
        runtime, _ = owned(request, body.session_id, create=False)
        with runtime.session_store(body.session_id, qibu=True) as store:
            tools = QibuTools(store)
            action_date = today()
            try:
                item = tools.change(str(body.action_id), body.operation, action_date, body.day)
            except LookupError as error:
                raise HTTPException(404, str(error)) from error
            except ActionConflict as error:
                raise HTTPException(409, str(error)) from error
            return {"action": item, "actions": tools.actions(action_date), "today": action_date}

    @app.post("/api/qibu/memory")
    def qibu_memory(body: QibuMemoryRequest, request: Request):
        runtime, owner = owned(request, body.session_id, create=False)
        if body.operation != "forget" and body.draft_id is None:
            raise HTTPException(422, "请选择一条记忆提议。")
        try:
            runtime.memory.change(owner, body.session_id, body.operation, body.draft_id)
        except LookupError as error:
            raise HTTPException(404, str(error)) from error
        except MemoryConflict as error:
            raise HTTPException(409, str(error)) from error
        return {"memory": runtime.memory.get(owner)}

    if (consumer / "index.html").is_file():
        app.mount("/qibu", StaticFiles(directory=consumer, html=True), name="qibu")
        if config.qibu_home:
            @app.get("/", include_in_schema=False)
            def qibu_root():
                return RedirectResponse("/qibu/")
    if (frontend / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="demo")
    elif not (config.qibu_home and (consumer / "index.html").is_file()):
        @app.get("/", include_in_schema=False)
        def root():
            return RedirectResponse("/docs")

    return app


def _web_intent(options, parser) -> IntentModel | None:
    if options.no_intent_model:
        if options.intent_adapter or options.intent_closed_choice or options.intent_examples:
            parser.error("--no-intent-model 不能与意图模型参数同时使用。")
        return None
    base, adapter = options.intent_base, options.intent_adapter
    examples = options.intent_examples
    if base is None:
        if adapter or options.intent_closed_choice or examples:
            parser.error("手动指定意图模型参数时需要 --intent-base。")
        base = _PROJECT / ".venv/models/Qwen3-4B-Instruct-2507-4bit"
        adapter = _PROJECT / "experiments/intent_experiment/artifacts_cloud_4b/adapter"
        if not ((base / "model.safetensors").is_file() and (adapter / "adapter_model.safetensors").is_file()):
            return None
        local_examples = _PROJECT / "experiments/intent_experiment/phia_zh/extra.jsonl"
        examples = local_examples if local_examples.is_file() else None
    if not base.is_dir() or (adapter and not (adapter / "adapter_config.json").is_file()):
        parser.error("请检查本机意图模型和适配器目录。")
    try:
        return MlxIntent(base, adapter, closed_choice=options.intent_closed_choice, examples=examples)
    except ImportError as exc:
        parser.error(f"请安装意图模型依赖 .[intent]，或使用 --no-intent-model。{exc}")


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="运行 PersonalHealthAgent 的本地 Web 演示")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    model_options = parser.add_mutually_exclusive_group()
    model_options.add_argument("--model", help="Ollama 模型名")
    model_options.add_argument("--deepseek-env", type=Path, help="本地 DeepSeek 配置文件")
    skill_options = parser.add_mutually_exclusive_group()
    skill_options.add_argument("--skill-deepseek-env", type=Path, help="仅供栖步学习的 DeepSeek 配置文件")
    skill_options.add_argument("--skill-deepseek-prompt", action="store_true", help="在终端安全输入本次的学习密钥")
    intent_options = parser.add_mutually_exclusive_group()
    intent_options.add_argument("--intent-base", type=Path, help="本机 MLX 意图识别基座目录")
    intent_options.add_argument("--no-intent-model", action="store_true", help="禁用本机五类意图模型")
    parser.add_argument("--intent-adapter", type=Path, help="MLX 或实验导出的 PEFT Q/V LoRA 目录")
    parser.add_argument("--intent-examples", type=Path, help="本地五类中文意图例句 JSONL")
    parser.add_argument("--intent-closed-choice", action="store_true", help="直接对五个标签评分，PEFT 自动开启")
    parser.add_argument("--online-evidence", action="store_true", help="允许检索外部公开证据")
    parser.add_argument("--evidence-kb", type=Path, help="载入 kb-import 建好的本地证据索引")
    parser.add_argument("--reranker", help="已下载的本地 Transformers 精排模型或目录")
    parser.add_argument("--rag-trace-file", type=Path, help="将检索顺序写入本机文件，不进入聊天响应")
    parser.add_argument("--skill-root", type=Path)
    parser.add_argument("--de-version", default="v1")
    parser.add_argument("--evolution-root", type=Path, help="在本机工作台启用离线自进化，指定独立输出目录")
    parser.add_argument("--evidence-archive", type=Path, help="自进化时使用本地公开论文评测压缩包")
    parser.add_argument("--qibu-data-dir", type=Path, help="为栖步保存会话与行动的本地目录")
    parser.add_argument("--qibu-seed-db", type=Path,
                        help="用已经导入数据的 SQLite 文件作为栖步会话的数据种子")
    parser.add_argument("--qibu-home", action="store_true", help="根路径打开栖步用户端")
    options = parser.parse_args()
    skill_model = (DeepSeekWorkflow.prompt() if options.skill_deepseek_prompt else
                   DeepSeekWorkflow(options.skill_deepseek_env) if options.skill_deepseek_env else None)
    model = Ollama(options.model) if options.model else None
    if options.deepseek_env:
        model = DeepSeekWorkflow(options.deepseek_env)
    skills = SkillRegistry(options.skill_root, {"DE": options.de_version})
    config = WebConfig(model=model, tool_model=model, online_evidence=options.online_evidence, skills=skills,
                       skill_model=skill_model,
                       intent_model=_web_intent(options, parser),
                       evolution_root=options.evolution_root, evidence_archive=options.evidence_archive,
                       qibu_dir=options.qibu_data_dir, qibu_home=options.qibu_home,
                       qibu_seed_db=options.qibu_seed_db,
                       evidence_kb=options.evidence_kb,
                       reranker=LocalReranker(options.reranker) if options.reranker else None,
                       rag_trace_file=options.rag_trace_file)
    uvicorn.run(create_app(config), host=options.host, port=options.port, proxy_headers=False)


if __name__ == "__main__":
    main()
