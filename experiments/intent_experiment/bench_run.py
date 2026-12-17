"""Replay the production intent boundary, without calling agents, tools or any service."""
import argparse
import json
import time
from datetime import date
from pathlib import Path

from health_agent.domain import Context, Intent, Metric, Status
from health_agent.mlx_intent import MlxIntent
from health_agent.router import Router
from .bench_data import GOALS_SHA256, LOCAL, ROOT, digest, rows


AS_OF = date(2024, 12, 15)
HISTORY = {
    "steps": ("帮我看看上周的步数", "步数日均 8,383 步", {"last_query": {
        "metric": "steps", "start": "2024-12-02", "end": "2024-12-08"}}),
    "sleep": ("想查上周的睡眠时长", "睡眠日均 6 小时 41 分", {"last_query": {
        "metric": "sleep_hours", "start": "2024-12-02", "end": "2024-12-08"}}),
    "goal": ("把步数目标设为每天8500步", "把步数目标设为每天 8500 步？",
             {"pending_goal": {"metric": "steps", "target": 8500}}),
    "nap": ("今天午休二十分钟", "午休 20 分钟", {"pending_action": {"kind": "nap", "days": 1}}),
    "target": ("我的每日步数目标是多少？", "你的每日步数目标是 8000 步。", {"intent_metric": "steps"}),
}
MODES = ("rules", "base", "lora")


class Meter:
    def __init__(self, model):
        self.model = model
        self.calls = self.hits = self.failures = 0

    def choose(self, system, payload, choices):
        self.calls += 1
        if self.model.examples and self.model.examples.augment(payload) is not payload:
            self.hits += 1
        prediction = self.model.choose(system, payload, choices)
        if prediction not in choices:
            self.failures += 1
        return prediction


def predict(router, text, history="none"):
    # Never pass reference labels, source families, question IDs or previous predictions to the router.
    recent, state = (), {}
    if history != "none":
        prompt, answer, state = HISTORY[history]
        recent = ((prompt, answer),)
    context = Context(None, None, recent, {Metric.SLEEP: 8.0, Metric.STEPS: 8000})
    start = time.perf_counter()
    route = router.plan(text, context, AS_OF, state=state)
    d = route.decision
    active = d.status == Status.ACTIVE
    proposal = active and (d.operation in {"draft_action", "confirm_goal", "propose"} or any(
        t.intent == Intent.SET_GOAL and t.status == Status.ACTIVE for t in route.tasks))
    return dict(predicted=d.intent.value, operation=d.operation, metrics=list(d.metrics),
                windows=[[w.start.isoformat(), w.end.isoformat()] for w in d.windows],
                status=d.status.value, proposal=proposal, model_choices=route.model_choices,
                ms=round(1000 * (time.perf_counter() - start), 2))


def run(mode, base, adapter, *, goals=False):
    path = LOCAL / ("goals_zh.jsonl" if goals else "cases.jsonl")
    fingerprint = digest(path.read_bytes())
    expected = GOALS_SHA256 if goals else json.loads((LOCAL / "manifest.json").read_bytes())["sha256"]
    if fingerprint != expected:
        raise ValueError("评测集与清单不一致")
    cases = rows(path)
    if goals:
        cases = [{**r, "id": r["id"] + "-" + h, "history": h} for h in ("none", "target") for r in cases]
    model = None
    if mode != "rules":
        model = Meter(MlxIntent(base, adapter if mode == "lora" else None, closed_choice=True,
                                examples=ROOT / "phia_zh/extra.jsonl"))
    router = Router(model, evidence=True, coaching=True, local_knowledge=True)
    out = LOCAL / (f"goals-{mode}.jsonl" if goals else f"{mode}.jsonl")
    predictions = []
    for n, row in enumerate(cases, 1):
        if model:
            model.calls = model.hits = model.failures = 0
        result = predict(router, row["text"], row.get("history", "none"))
        if model and len(result["model_choices"]) != model.calls:
            raise RuntimeError(f"模型调用未正常返回 {row['id']}")
        result.update(id=row["id"], sha256=fingerprint, retrieval=model.hits if model else 0,
                      invalid=model.failures if model else 0)
        predictions.append(json.dumps(result, ensure_ascii=False))
        if n % 100 == 0:
            print(mode, n, len(cases), flush=True)
    out.write_text("\n".join(predictions) + "\n")
    print(mode, "done", len(predictions), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("--goals", action="store_true", help="单独复测本地的目标进度语料，比较有无明确前文")
    p.add_argument("--base", type=Path, default=Path(".venv/models/Qwen3-4B-Instruct-2507-4bit"))
    p.add_argument("--adapter", type=Path, default=ROOT / "artifacts_cloud_4b/adapter")
    args = p.parse_args()
    run(args.mode, args.base, args.adapter, goals=args.goals)


if __name__ == "__main__":
    main()
