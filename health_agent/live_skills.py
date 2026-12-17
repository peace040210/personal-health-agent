"""Per-browser Qibu skills learned from actual turns. The workbench never writes here."""

import hashlib
import hmac
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone

from . import generated_retrieval as retrieval, generated_skill as query
from .domain import BusinessIntent as Kind, Intent, Route, Status
from .evidence import EvidenceResearch, Finding, JointTrace
from .evidence_sources import EvidenceSources
from .intent import metric_names, metric_selection
from .measurements import MeasurementReader, Reply
from .qibu_memory import QibuMemory
from .skill_probe import probe_retry
from .skill_repairs import available_metrics, definition_term, lookup_alias, lookup_decision, verify_definition
from .skills import SkillRegistry

_BRANCHES = {"on_empty": "严格检索没有结果", "on_partial": "严格检索只找到不充分的资料"}


class LearningConflict(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    kind: str
    signature: str
    value: str
    label: str


class SkillLedger:
    """Use the same SQLite transaction for the learned rule and the corresponding chat reply."""

    def __init__(self, db: sqlite3.Connection, memory: QibuMemory, owner: str, model=None):
        self.model = model
        self.db, self.owner, self.secret = db, owner, memory.secret
        db.execute("ATTACH DATABASE ? AS account", (str(memory.path),))

    @contextmanager
    def write(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            # Acquire the attached account's write lock before any reads. On a busy
            # server a later read-to-write upgrade can fail immediately with SQLITE_BUSY.
            self.db.execute("INSERT OR IGNORE INTO account.learning_state(owner) VALUES (?)", (self.owner,))
            yield

    def signature(self, noun: str) -> str:
        return hmac.new(self.secret, (self.owner + ":" + noun).encode(), "sha256").hexdigest()

    def state(self) -> tuple[int, bool, int]:
        row = self.db.execute("SELECT version, enabled, failures FROM account.learning_state WHERE owner=?",
                              (self.owner,)).fetchone()
        return (row[0], bool(row[1]), row[2]) if row else (0, True, 0)

    def rules(self) -> list[Rule]:
        return [Rule(*row) for row in self.db.execute("""
            SELECT kind, signature, value, label FROM account.learning_rule WHERE owner=? ORDER BY version DESC
        """, (self.owner,))]

    def ai_enabled(self) -> bool:
        row = self.db.execute("SELECT enabled FROM account.ai_learning WHERE owner=?", (self.owner,)).fetchone()
        return bool(row and row[0])

    def pending(self, key):
        row = self.db.execute("""SELECT program FROM account.ai_trial
            WHERE owner=? AND signature=? AND status='pending' ORDER BY id DESC LIMIT 1""",
                              (self.owner, key)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def _trial(self, key, status, reason, program):
        self.db.execute("DELETE FROM account.ai_trial WHERE owner=? AND signature=? AND status='pending'",
                        (self.owner, key))
        self.db.execute("""INSERT INTO account.ai_trial(owner, signature, status, reason, program)
            VALUES (?, ?, ?, ?, ?)""", (self.owner, key, status, reason, json.dumps(program, ensure_ascii=False)))
        self.db.execute("""DELETE FROM account.ai_trial WHERE owner=? AND id NOT IN (
            SELECT id FROM account.ai_trial WHERE owner=? ORDER BY id DESC LIMIT 64
        )""", (self.owner, self.owner))

    def ai_status(self):
        pending = self.db.execute("SELECT count(*) FROM account.ai_trial WHERE owner=? AND status='pending'",
                                  (self.owner,)).fetchone()[0]
        result = dict(available=self.model is not None, enabled=self.ai_enabled(), pending=pending,
                      model=getattr(self.model, "MODEL", "DeepSeek") if self.model else "")
        row = self.db.execute("""SELECT status, reason, program FROM account.ai_trial
            WHERE owner=? ORDER BY id DESC LIMIT 1""", (self.owner,)).fetchone()
        if row:
            program = json.loads(row[2]) or {}
            params = {k: program[k] for k in ("pattern", "cue", "metric", "windows", "operation", "predicate",
                                              "branch", "step_terms", "sleep_terms") if program.get(k)}
            result["latest"] = dict(status=row[0], reason=row[1], plan=params,
                                    **{k: program.get(k, "") for k in ("name", "diagnosis", "instructions")})
        return result

    def status(self) -> dict:
        version, enabled, failures = self.state()
        rules, seen = [], set()
        for item in self.rules():
            key = (item.kind, item.signature.split(":")[0])
            if key not in seen:
                rules.append(item.label)
                seen.add(key)
        recent = [{"summary": summary, "at": at} for summary, at in self.db.execute("""
            SELECT summary, at FROM account.learning_event WHERE owner=? ORDER BY id DESC LIMIT 8
        """, (self.owner,))]
        return dict(version=version, enabled=enabled, failures=failures, rules=rules, recent=recent,
                    can_rollback=bool(rules), ai=self.ai_status())

    def _event(self, summary: str):
        self.db.execute("INSERT INTO account.learning_event(owner, summary, at) VALUES (?, ?, ?)",
                        (self.owner, summary, datetime.now(timezone.utc).isoformat()))
        self.db.execute("""DELETE FROM account.learning_event WHERE owner=? AND id NOT IN (
            SELECT id FROM account.learning_event WHERE owner=? ORDER BY id DESC LIMIT 32
        )""", (self.owner, self.owner))

    def change(self, operation: str, version: int) -> dict:
        with self.write():
            current, enabled, _ = self.state()
            if version != current:
                raise LearningConflict("学习记录已经更新，请刷新后再试。")
            if operation in ("enable_ai", "disable_ai"):
                value = operation == "enable_ai"
                if value and not self.model:
                    raise LearningConflict("本机未配置 DeepSeek。")
                if value == self.ai_enabled():
                    return self.status()
                self.db.execute("INSERT OR REPLACE INTO account.ai_learning VALUES (?, ?)", (self.owner, value))
                if not value:
                    self.db.execute("DELETE FROM account.ai_trial WHERE owner=? AND status='pending'", (self.owner,))
                summary = "已允许 DeepSeek 分析脱敏失败记录。" if value else "已关闭 DeepSeek 分析，已清除待确认候选。"
            elif operation == "rollback":
                enabled = False
                last = self.rules()
                deleted = self.db.execute("""DELETE FROM account.learning_rule WHERE owner=? AND version=(
                    SELECT MAX(version) FROM account.learning_rule WHERE owner=?)""", (self.owner, self.owner))
                if not deleted.rowcount:
                    raise LearningConflict("没有可以撤销的规则。")
                summary = "已撤销最近一条规则，并暂停学习。"
                if last[0].kind in {"generated", "generated_de"}:
                    self._trial(last[0].signature.split(":")[0], "rolled_back", summary,
                                json.loads(last[0].value)["program"])
            elif operation in {"pause", "resume"}:
                if enabled == (operation == "resume"):
                    return self.status()
                summary = "已暂停学习，保留当前规则。" if enabled else "已恢复学习。"
                enabled = operation == "resume"
            else:
                raise LearningConflict("未知操作。")
            self.db.execute("""
                INSERT INTO account.learning_state(owner, version, enabled) VALUES (?, ?, ?)
                ON CONFLICT(owner) DO UPDATE SET version=excluded.version, enabled=excluded.enabled
            """, (self.owner, current + 1, enabled))
            self._event(summary)
            return self.status()

    def save(self, version: int, summary: str, rule: Rule | None, *, failed: bool, trial=None):
        current, enabled, _ = self.state()
        if not enabled or current != version:
            raise LearningConflict("学习状态已经变化，本次未更新。")
        if trial:
            self._trial(*trial)
        if rule and len(self.rules()) >= 64:
            raise LearningConflict("本地规则已达上限，请先撤销不需要的规则。")
        if rule:
            version += 1
            self.db.execute("""INSERT INTO account.learning_rule VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner, kind, signature) DO UPDATE SET
                version=excluded.version, value=excluded.value, label=excluded.label""",
                            (self.owner, version, rule.kind, rule.signature, rule.value, rule.label))
        self.db.execute("""
            INSERT INTO account.learning_state(owner, version, failures) VALUES (?, ?, ?)
            ON CONFLICT(owner) DO UPDATE SET version=excluded.version, failures=failures+excluded.failures
        """, (self.owner, version, int(failed)))
        self._event(summary)


class LiveSkills:
    def __init__(self, ledger: SkillLedger, base: SkillRegistry, reader: MeasurementReader, as_of: date):
        self.ledger, self.reader, self.as_of = ledger, reader, as_of
        self.db = ledger.db
        with self.db:
            self.db.execute("BEGIN")
            self.version, self.enabled, _ = ledger.state()
            self.rules = ledger.rules()
            self.model = ledger.model if self.enabled and ledger.ai_enabled() else None
        self.trial = None
        self.programs = {}
        self.safe_route = False
        for r in self.rules:
            if r.kind == "generated":
                self.programs.setdefault(r.signature.split(":")[0], json.loads(r.value)["program"])
        self.examined = False
        self.note = ""
        self.failure = False
        self.rule: Rule | None = None
        self.offer: dict | None = None
        self.skills = base
        self.retries = set()
        retry_rules = [r for r in self.rules if r.kind == "retry" and r.signature in _BRANCHES]
        if retry_rules:
            de = base.start().activate("DE")
            policy = de.evidence_policy()
            # Never apply a rule learned on one base policy to a replacement base.
            identity = self._base_id(de)
            self.retries = {r.signature for r in retry_rules if r.value == identity}
            if self.retries:
                self.skills = base.with_policy(policy.revise(**{key: "metrics" for key in self.retries}))
        self.base = base

    @staticmethod
    def _base_id(de):
        key = [de.metadata.version, de.evidence_policy().export()]
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()

    def last_turn(self):
        row = self.db.execute("SELECT turn_id, message, reply FROM qibu_history ORDER BY id DESC LIMIT 1").fetchone()
        return (row[0], row[1], json.loads(row[2])) if row else (None, "", {})

    def install(self, evidence):
        identity = self._base_id(self.base.start().activate("DE"))
        programs = [json.loads(r.value) for r in self.rules if r.kind == "generated_de"]
        retrieval.install(evidence, [p["program"] for p in programs if p["base"] == identity])

    def _key(self, form):
        return self.ledger.signature(form.pattern + ":" + form.alias) if form.alias else form.key

    def _candidate(self, text, form, original):
        exact = self.programs.get(self._key(form))
        if exact:
            return query.execute(exact, form)
        # A learned fragment can transfer to a new phrasing only on the same
        # independently detected conflict. It cannot override a correct decision.
        check = query.crosscheck(text, form, original, self.as_of)
        if check:
            for program in self.programs.values():
                cue = program.get("cue")
                if cue and cue in form.pattern and program["metric"] == "M":
                    result = query.execute({**program, "pattern": form.pattern}, form)
                    if query.matches(result, check):
                        return result
        return None

    def _regresses(self, program, form, text):
        # Check earlier successful literal requests in this conversation only.
        # Neither historical text nor measurements become part of the program.
        rows = self.db.execute("SELECT message, reply FROM qibu_history ORDER BY id DESC LIMIT 24")
        for old_text, raw in rows:
            if old_text == text:
                continue
            reply = json.loads(raw)
            if reply.get("agents") != ["DS"] or reply.get("understanding") not in ("rules", "intent_model"):
                continue
            old_form = query.shape(old_text, self.as_of)
            if not old_form or not old_form.metric or self._key(old_form) != self._key(form):
                continue
            trusted = query.corrected(old_text, self.as_of)
            if not trusted or trusted.metric != old_form.metric:
                continue
            expected = self.reader.read(trusted, old_text)[0]
            if expected.title != reply.get("title") or expected.agents != ("DS",):
                continue
            actual = query.execute(program, old_form)
            if actual and not query.matches(actual, trusted):
                return True
        return False

    def _propose(self, text, form, observed, target=None, correction="", *, automatic=False):
        key = self._key(form)
        prior = self.programs.get(key)
        pending = self.ledger.pending(key)
        if pending and target is None:
            self.note = "已有候选技能，等待你确认原意。"
            return
        program = pending
        if not program or query.verify(program, form, target, self.reader, text, correction):
            program = query.synthesize(self.model, form, observed, None if automatic else target, pending or prior)
        rejected = ""
        # A decidable structural failure can be repaired once without a user
        # label. Recheck authorization before a second paid network request.
        if automatic and program and (rejected := query.plan_error(program, form, target)):
            if self.ledger.state()[:2] == (self.version, True) and self.ledger.ai_enabled():
                revised = query.synthesize(self.model, form, {**observed, "validation_error": rejected},
                                           prior=program)
                if revised:
                    program = revised
        if not program:
            status = "failed"
            self.note = "DeepSeek 未返回有效的只读方案，保留现有技能。"
        elif target is None:
            status = "pending"
            self.note = "DeepSeek 已提出候选技能，尚需确认原意，暂未生效。"
        elif reason := query.verify(program, form, target, self.reader, text, correction):
            status = "rejected"
            self.note = reason + "未启用该技能。"
        elif self._regresses(program, form, text):
            status = "rejected"
            self.note = "新方案会改变本会话已有的可核实查询，未启用。"
        else:
            status = "accepted"
            value = dict(program=program, document=query.skill_document(program))
            self.rule = Rule("generated", f"{key}:{self.version + 1}", json.dumps(value, ensure_ascii=False),
                             f"DeepSeek · {program['name']}（v{self.version + 1}）")
            self.note = ("原问题复算和两次变更日期检查通过。DeepSeek 已"
                         + ("修订" if prior else "生成") + f"「{program['name']}」，已自动生效。")
        if rejected and status == "accepted":
            self.note = "初稿未通过，模型已按核验结果改写。" + self.note
        self.trial = (key, status, self.note, program)

    def observe(self, text, reply, answer, turn_id):
        decision = reply.decision
        if (not self.enabled or not self.safe_route or not decision or not query.eligible(decision)
                or not (form := query.shape(text, self.as_of)) or answer.get("draft") or answer.get("memory_draft")):
            return
        answer["feedback"] = {"turn_id": turn_id}
        if (self.model and not self.trial and not self.rule
                and (decision.status is Status.UNCERTAIN or not decision.windows)):
            self.failure = True
            self._propose(text, form, query.describe(decision))

    @staticmethod
    def _observed(old):
        d = old.get("decision") or {}
        return dict(intent=d.get("intent"), metric=next(iter(d.get("metrics", [])), None),
                    operation=d.get("operation"), status=d.get("status"), comparison=d.get("comparison"),
                    period_days=[(date.fromisoformat(w["end"]) - date.fromisoformat(w["start"])).days + 1
                                 for w in d.get("windows", [])])

    def feedback(self, turn_id: str, correction: str, encode) -> dict:
        latest, message, old = self.last_turn()
        if (not self.enabled or not turn_id or latest != turn_id
                or old.get("feedback", {}).get("turn_id") != turn_id):
            raise LearningConflict("只能纠正当前会话最后一条尚未处理的只读查询。")
        form = query.shape(message, self.as_of)
        target = query.corrected(correction, self.as_of)
        if not form or not target:
            raise LearningConflict("请写清一次查询的指标、日期和统计方式。")
        target = replace(target, source="user_correction")
        reply, state = self.reader.read(target, correction)
        if reply.agents != ("DS",):
            raise LearningConflict("这次纠正无法通过本地查询核实。")
        prior = old.get("decision", {})
        fields = ("metrics", "windows", "operation", "comparison", "threshold", "focus_first")
        encoded = encode(target)
        if all(prior.get(k) == encoded.get(k) for k in fields) and old["title"] == reply.title:
            self.note = "重新查询的结果与原回复相同，未学习。"
        elif self.model:
            self.failure = not (old.get("repair") or prior.get("status") == "uncertain")
            self._propose(message, form, self._observed(old), target, correction)
        else:
            self.note = "已按你的纠正重新查询，未调用 DeepSeek。"
        return self._replace(latest, old, reply, target, state, encode)

    def _replace(self, latest, old, reply, decision, state, encode, **extra):
        answer = encode(replace(reply, decision=decision, intent=decision.intent.value, understanding=decision.source))
        answer.update(learning_note=self.note, **extra)
        # No model or network access while the browser's account is locked.
        with self.ledger.write():
            now, _, current = self.last_turn()
            if now != latest or old != current:
                raise LearningConflict("这条纠正已经失效，请重新提问。")
            self.ledger.save(self.version, self.note, self.rule, failed=self.failure, trial=self.trial)
            self.db.execute("UPDATE qibu_history SET reply=? WHERE turn_id=?", (json.dumps(answer), latest))
            self.db.execute("INSERT OR REPLACE INTO qibu_context VALUES (1, ?)", (json.dumps(state),))
            return {"reply": answer, "learning": self.ledger.status()}

    def _correction(self, message, offer, metric, previous):
        if (not self.enabled or not offer or offer["version"] != self.version
                or offer["as_of"] != self.as_of.isoformat()):
            raise LearningConflict("这条纠正已失效，请重新提问。")
        noun = lookup_alias(message)
        decision = lookup_decision(message, metric, self.as_of)
        if not noun or not decision or not any(o["metric"] == metric for o in offer["options"]):
            raise LearningConflict("请选择本次问题的可用指标。")
        options = available_metrics(self.reader, message, self.as_of)
        if metric not in options:
            raise LearningConflict("记录有变化，无法验证本次纠正。")
        if self.model and (form := query.shape(message, self.as_of)):
            self._propose(message, form, self._observed(previous), decision, message)
            return replace(decision, source="user_correction")
        label = options[metric]
        self.rule = Rule("metric", self.ledger.signature(noun), metric, f"第 {self.version + 1} 版确认的说法用于查询{label}")
        self.note = f"已按原日期核对{label}记录。下次用这个说法查其他日期时，会重新查数。"
        return replace(decision, source="user_correction")

    def repair(self, turn_id: str, metric: str, encode) -> dict:
        latest, message, old = self.last_turn()
        if not latest or latest != turn_id:
            raise LearningConflict("只能纠正当前会话最后一条待澄清的问题。")
        if old.get("correction") == metric:
            return {"reply": old, "learning": self.ledger.status()}
        decision = self._correction(message, old.get("repair"), metric, old)
        reply, state = self.reader.read(decision, message)
        return self._replace(latest, old, reply, decision, state, encode, correction=metric)

    def independent_question(self, text: str) -> bool:
        # A standalone foreign term or a confirmed nickname must not silently inherit
        # an unrelated previous metric. Ordinary followups keep their normal context.
        if self.programs and (form := query.shape(text, self.as_of)) and self._key(form) in self.programs:
            return True
        if definition_term(text) and not metric_names(text):
            return True
        noun = lookup_alias(text)
        return bool(noun and any(r.kind == "metric" and r.signature == self.ledger.signature(noun)
                                 for r in self.rules))

    def known_definition(self, text, knowledge) -> Reply | None:
        term = definition_term(text)
        if term and knowledge and not metric_names(text):
            for rule in self.rules:
                if rule.kind == "term" and term in rule.value.split("|"):
                    hit = verify_definition(knowledge, term, rule.signature)
                    if hit:
                        self.note = "命中已学习的术语，已重新核对本地原文。"
                        return hit.reply
        return None

    def _single_request(self, route: Route, text: str) -> bool:
        d = route.decision
        if (not query.eligible(d) or route.unsupported_journeys
                or any(t.target is not None or t.analysis_question or t.evidence_question for t in route.tasks)):
            return False
        if len(route.tasks) <= 1:
            return all(t.intent in (Intent.ANALYZE, Intent.EXPLAIN) for t in route.tasks)
        # A local classifier can turn a date fragment into an extra analysis
        # or goal review. Require a single read without the classifier, one
        # literal statistic, and the same metric and window in every task.
        if (d.source != "intent_model" or d.operation != "multiple" or not query.single_statistic(text)
                or any(t.intent not in (Intent.ANALYZE, Intent.REVIEW) or t.status is not Status.ACTIVE
                       or t.metrics != d.metrics or len(t.windows) != 1 for t in route.tasks)):
            return False
        plain = query.corrected(text, self.as_of)
        return bool(plain and all(t.windows == plain.windows for t in route.tasks))

    def adapt(self, route: Route, text: str, evidence: EvidenceResearch) -> tuple[Route, Reply | None]:
        d = route.decision
        self.safe_route = self._single_request(route, text)
        if self.safe_route and (form := query.shape(text, self.as_of)):
            if learned := self._candidate(text, form, d):
                self.note = "已使用 DeepSeek 生成的技能，按本次问题重新查询。"
                return Route(decision=learned), None
            if self.model and (check := query.crosscheck(text, form, d, self.as_of)):
                self.failure = True
                self._propose(text, form, query.describe(d), check, text, automatic=True)
                if self.rule:
                    return Route(decision=query.execute(self.trial[3], form)), None
                # Keep the offer available when the ambiguity still needs
                # clarification. Never replace the model's rejected plan with a guess.
        if (d.intent is Kind.UNKNOWN and d.status is Status.UNCERTAIN and d.operation in ("", "clarify_metric")
                and not route.unsupported_journeys and len(route.tasks) <= 1
                and all(t.intent in (Intent.ANALYZE, Intent.EXPLAIN) and t.status is Status.UNCERTAIN
                        and not t.metrics for t in route.tasks)):
            term = definition_term(text)
            if term and self.enabled and evidence.knowledge and not metric_names(text):
                self.failure = True
                hit = verify_definition(evidence.knowledge, term)
                if hit and not any(r.signature == hit.key for r in self.rules):
                    self.rule = Rule("term", hit.key, "|".join(hit.terms),
                                     f"从本地资料识别 {'、'.join(hit.terms)}（{hit.name}）")
                    self.note = f"原先没能识别这个术语，已从本地原文核对并学会“{hit.name}”的说法。"
                    return route, hit.reply
                self.note = "未能唯一核实术语及其出处，未学习。"
            elif alias := lookup_alias(text):
                signature = self.ledger.signature(alias)
                matched = next((r for r in self.rules if r.kind == "metric" and r.signature == signature), None)
                if matched:
                    if decision := lookup_decision(text, matched.value, self.as_of):
                        self.note = "按你之前确认的说法识别指标，已按这次的日期查询。"
                        return Route(decision=decision), None
                elif self.enabled:
                    options = available_metrics(self.reader, text, self.as_of)
                    if options:
                        self.failure = True
                        self.note = "这次没认出指标。确认后只学习指标的说法，不保存查到的数值。"
                        self.offer = dict(version=self.version, as_of=self.as_of.isoformat(),
                                          options=[dict(metric=k, label=v) for k, v in options.items()])
        elif (self.enabled and d.intent in {Kind.QUERY, Kind.ANALYZE} and d.status is Status.ACTIVE
              and d.metric and metric_selection(text) and metric_names(text) == (d.metric,)):
            _, message, previous = self.last_turn()
            if offer := previous.get("repair"):
                try:
                    candidate = lookup_decision(message, d.metric, self.as_of)
                    if not candidate or candidate.windows != d.windows or candidate.operation != d.operation:
                        return route, None
                    correction = self._correction(message, offer, d.metric, previous)
                except LearningConflict:
                    return route, None
                return Route(decision=correction), None
        return route, None

    def examine(self, trace: JointTrace, sources: EvidenceSources) -> tuple[Finding, ...]:
        if self.examined or self.rule or self.offer or not trace.available or len(trace.attempts) != 2:
            return ()
        # Bound additional public retrieval to one query across the entire turn.
        self.examined = True
        field = "on_empty" if not trace.attempts[0][1] else "on_partial"
        if field in self.retries and trace.attempts[-1][0].name == "metrics_without_timing_filter":
            self.note = "本次按已学习的规则保留步数和睡眠指标补查。"
        if trace.direct or not self.enabled:
            return ()
        self.failure = True
        if self.model:
            result = retrieval.propose(self.model, self.skills, trace, sources)
            self.note = result.reason
            key = retrieval.signature(trace)
            if result.program and result.verified:
                value = dict(program=result.program, base=self._base_id(self.base.start().activate("DE")))
                self.rule = Rule("generated_de", f"{key}:{self.version + 1}", json.dumps(value),
                                 "DeepSeek · " + result.program["name"])
                self.note += "新检索技能已自动生效。"
            self.trial = (key, "accepted" if self.rule else "rejected", self.note, result.program)
            return result.verified
        if field in self.retries:
            self.note += "仍缺直接证据，保留原策略。"
            return ()
        result = probe_retry(self.skills, trace.scope, trace.attempts, sources)
        self.note = result.summary
        if result.policy is not None and result.verified and result.field == field:
            self.rule = Rule("retry", field, self._base_id(self.base.start().activate("DE")),
                             f"{_BRANCHES[field]}时，保留步数和睡眠指标补查，仍核对当晚时序")
            self.note += "这次已补上引文，后续会直接使用新规则。"
            return result.verified
        return ()

    def save(self, turn_id: str, answer: dict):
        if self.failure or self.rule:
            self.ledger.save(self.version, self.note, self.rule, failed=self.failure, trial=self.trial)
        if self.note:
            answer["learning_note"] = self.note
        if self.offer:
            answer["title"] = "你想查哪个指标？"
            answer["repair"] = {**self.offer, "turn_id": turn_id}
