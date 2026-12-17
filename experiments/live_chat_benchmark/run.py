"""Paired evaluation of live Qibu learning, using disposable browser profiles.

Run with --dir pointing to the directory produced by prepare.py. --discover-only
never asks for an API key. --replay accepts an earlier results directory and
feeds its structured outputs through the same verification and promotion path.
"""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
LIMITS = {"requests": 27, "prompt_tokens": 90_000, "completion_tokens": 40_000}
API = "/api/qibu/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def save(path, obj, *, keep_order=False):
    temp = path.with_suffix(".tmp")
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode() if keep_order else encode(obj)
    temp.write_bytes(data + b"\n")
    temp.replace(path)


def cases_for(directory, name):
    # Call only for discovery until the learning state has been locked.
    manifest = json.loads((directory / "manifest.json").read_bytes())
    spec = manifest["splits"][name]
    raw = (directory / f"{name}.jsonl").read_bytes()
    if sha(raw) != spec["sha256"]:
        raise ValueError(f"Question hash mismatch for {name}")
    cases = [json.loads(line) for line in raw.splitlines()]
    if (len(cases) != spec["count"] or len({c["id"] for c in cases}) != len(cases)
            or any(c["split"] != name for c in cases)):
        raise ValueError(f"Invalid question set for {name}")
    return cases


class Replay:
    """A replay is valid only for the same prompts in the same order."""
    def __init__(self, directory):
        self.calls = json.loads((directory / "programs.json").read_bytes())["calls"]
        self.index = 0

    def take(self, fingerprint):
        if self.index >= len(self.calls) or self.calls[self.index]["request_sha256"] != fingerprint:
            raise AssertionError("Replay diverged from the recorded synthesis requests")
        call = self.calls[self.index]
        self.index += 1
        return call["program"], call["usage"]


class Meter:
    """Allow model traffic only while learning from discovery failures."""
    def __init__(self, model, output):
        self.model = model
        self.output = output
        self.calls = []
        self.phase = ""
        self.blocked = []
        self.missing_usage = False
        self.MODEL = getattr(model, "MODEL", "offline-replay")
        self.last_usage = {}
        self.totals = {key: 0 for key in LIMITS}

    def report(self):
        return {"mode": "replay" if isinstance(self.model, Replay) else "live",
                "model": getattr(self.model, "MODEL", None), "limits": LIMITS, "usage": self.totals,
                "missing_usage": self.missing_usage, "blocked": self.blocked,
                "network_requests": 0 if isinstance(self.model, Replay) else len(self.calls)}

    def flush(self):
        # Generated Markdown embeds JSON in provider order. Replaying a sorted
        # dictionary would change the document and break the freeze checksum.
        save(self.output / "programs.json", {**self.report(), "calls": self.calls}, keep_order=True)

    def structured(self, system, payload, schema, *, max_tokens=640):
        if self.phase not in {"automatic", "feedback"}:
            raise AssertionError("Synthesis requested outside the discovery phase")
        # Reserve one token per UTF-8 byte for both strings passed to the
        # gateway, including its JSON schema suffix, plus chat framing slack.
        wire = (system + "\n输出须符合以下 JSON Schema：\n" + json.dumps(schema, ensure_ascii=False)
                + json.dumps(payload, ensure_ascii=False)).encode("utf-8")
        reservation = {"requests": 1, "prompt_tokens": len(wire) + 512, "completion_tokens": max_tokens}
        fingerprint = sha(encode([system, payload, schema, max_tokens]))
        if (self.missing_usage or type(max_tokens) is not int or max_tokens <= 0 or
                any(self.totals[k] + reservation[k] > LIMITS[k] for k in LIMITS)):
            self.blocked.append({"phase": self.phase, "request_sha256": fingerprint})
            self.flush()
            return None
        self.totals["requests"] += 1
        if isinstance(self.model, Replay):
            program, usage = self.model.take(fingerprint)
        else:
            program = self.model.structured(system, payload, schema, max_tokens=max_tokens)
            usage = self.model.last_usage
        # Persist only allowed response fields and numeric provider usage. Never
        # serialize a client, prompt, HTTP header, exception string or cookie.
        usage = usage if isinstance(usage, dict) else {}
        self.last_usage = {k: usage[k] for k in ("prompt_tokens", "completion_tokens")
                           if type(usage.get(k)) is int and usage[k] >= 0}
        self.missing_usage = len(self.last_usage) != 2
        for key, value in self.last_usage.items():
            self.totals[key] += value
        if program is not None and (not isinstance(program, dict) or not set(program) <= set(schema["properties"])):
            program = None
        self.calls.append({"phase": self.phase, "request_sha256": fingerprint,
                           "usage": self.last_usage, "program": program})
        self.flush()
        if any(self.totals[k] > LIMITS[k] for k in LIMITS):
            raise AssertionError("Provider exceeded reserved usage")
        return program


def correction(case):
    """Rephrase the requested computation using input slots only, never a result."""
    names = {"steps": "步数", "sleep_hours": "睡眠时长", "deep_sleep_hours": "深睡时间",
             "light_sleep_hours": "浅睡时间", "rem_sleep_hours": "快速眼动睡眠时间",
             "awake_minutes": "夜间清醒时间", "hrv_ms": "HRV", "resting_hr_bpm": "静息心率"}
    metric = names[case["metric"]]
    a, b, op = case["start"], case["end"], case["operation"]
    span = f"{a}到{b}"
    if op == "count_if":
        relation = {"lt": "低于", "gt": "超过"}[case["relation"]]
        quantity = str(case["threshold"]).removesuffix(".0") + case["unit"]
        return f"{span}，{metric}{relation}{quantity}的有多少天？"
    return {"value": f"{a}的{metric}是多少？", "sum": f"{span}的{metric}合计是多少？",
            "argmax": f"{span}哪天{metric}最高？", "argmin": f"{span}哪天{metric}最低？",
            "mean": f"{span}的平均{metric}是多少？", "compare": f"{b}的{metric}和前一天相比相差多少？"}[op]


def post(client, endpoint, **data):
    response = client.post(API + endpoint, json=data)
    response.raise_for_status()
    return response.json()


def learning(client, session, operation=None):
    response = client.get(API + "learning", params={"session_id": session})
    response.raise_for_status()
    state = response.json()
    if operation:
        state = post(client, "learning", session_id=session, operation=operation, version=state["version"])
    if operation == "pause" and state["enabled"]:
        raise AssertionError("Learning did not pause")
    return state


def assess(case, reply):
    from .score import score

    result = score(case, reply)
    return {"score": result, "source": reply.get("decision", {}).get("source"),
            **{k: reply.get(k) for k in ("title", "lines", "decision", "learning_note")}}


def ask(client, case, question=None):
    session, turn = str(uuid4()), str(uuid4())
    reply = post(client, "chat", session_id=session, turn_id=turn, message=question or case["question"])
    return assess(case, reply), session, turn, bool(reply.get("feedback"))


def discover(client, cases, *, feedback=True):
    from health_agent.generated_skill import shape

    rows, failures = [], []
    for case in cases:
        before, _, _, _ = ask(client, case)
        record = {"id": case["id"], "operation": case["operation"], "before": before}
        rows.append(record)
        if before["score"]["passed"]:
            continue
        form = shape(case["question"], date(2024, 12, 15))
        record["pattern"] = form.pattern if form else None
        if feedback:
            text = correction(case)
            check, _, _, _ = ask(client, case, text)
            record.update(correction=text, correction_check=check)
        failures.append((case, record))
    summary = {"n": len(rows), "passed": len(rows) - len(failures),
               "errors": dict(Counter(e for _, r in failures for e in r["before"]["score"]["errors"])),
               "correctable": sum(r["correction_check"]["score"]["passed"] for _, r in failures) if feedback else None}
    return {"summary": summary, "results": rows}, failures


def train(client, meter, session, failures, output):
    state = learning(client, session, "enable_ai")
    if not (state["enabled"] and state["ai"]["enabled"]):
        raise AssertionError("AI learning was not enabled")
    seen = set()
    trials = []
    for case, error in failures:
        pattern = error["pattern"]
        trial = {"id": case["id"], "pattern": pattern}
        trials.append(trial)
        if not pattern:
            trial["status"] = "unsupported_pattern"
        elif pattern in seen:
            trial["status"] = "duplicate"
        elif len(seen) >= LIMITS["requests"]:
            trial["status"] = "template_limit"
        else:
            seen.add(pattern)
            meter.phase = "automatic"
            start = len(meter.calls)
            auto, sid, turn, feedback = ask(client, case)
            current = learning(client, sid)
            trial.update(automatic=auto, auto_requests=len(meter.calls) - start,
                         auto_latest=current["ai"].get("latest") if len(meter.calls) > start else None,
                         feedback_offered=feedback)
            if auto["score"]["passed"]:
                trial["status"] = "automatic_pass" if trial["auto_requests"] else "reuse_pass"
            elif "correction_check" not in error:
                trial["status"] = "automatic_failed"
            elif not feedback:
                trial["status"] = "feedback_unavailable"
            elif not error["correction_check"]["score"]["passed"]:
                trial["status"] = "invalid_correction"
            else:
                meter.phase = "feedback"
                start = len(meter.calls)
                response = client.post(API + "feedback", json={"session_id": sid, "turn_id": turn,
                                                                "correction": error["correction"]})
                trial["feedback_requests"] = len(meter.calls) - start
                trial["correction"] = error["correction"]
                if response.status_code in (409, 422):
                    trial["status"] = f"feedback_http_{response.status_code}"
                else:
                    response.raise_for_status()
                    payload = response.json()
                    reply = assess(case, payload["reply"])
                    trial.update(feedback=reply, latest=payload["learning"]["ai"].get("latest"),
                                 status="feedback_pass" if reply["score"]["passed"] else "feedback_failed")
            meter.phase = ""
        save(output / "trials.json", trials)
    meter.phase = ""
    meter.flush()
    save(output / "trials.json", trials)
    if isinstance(meter.model, Replay) and meter.model.index != len(meter.model.calls):
        raise AssertionError("Saved model requests were not all replayed")
    return trials


def active_skills(directory):
    # Only one browser owns this throwaway database. Never copy its private settings.
    with closing(sqlite3.connect((directory / "account.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        skills = {}
        for version, signature, value in db.execute(
                "SELECT version, signature, value FROM learning_rule WHERE kind='generated' ORDER BY version DESC"):
            item = json.loads(value)
            key = signature.split(":")[0]
            # Some signatures are browser-specific HMACs. Keep them local.
            skills.setdefault(key, {"version": version, "program": item["program"], "document": item["document"]})
    return list(skills.values())


def compare(before, after, cases):
    pairs = []
    for case in cases:
        baseline = ask(before, case)[0]
        evolved = ask(after, case)[0]
        pairs.append({"id": case["id"], "operation": case["operation"], "selection": case["selection"],
                      "before": baseline, "after": evolved})
    return pairs


def totals(pairs):
    fixed = regressed = before = after = hits = hit_passed = 0
    for pair in pairs:
        old, new = pair["before"], pair["after"]
        a, b = old["score"]["passed"], new["score"]["passed"]
        before += a
        after += b
        fixed += not a and b
        regressed += a and not b
        hits += new["source"] == "deepseek_skill"
        hit_passed += new["source"] == "deepseek_skill" and b
    return {"n": len(pairs), "before": before, "after": after, "fixed": fixed, "regressed": regressed,
            "deepseek_skill": hits, "skill_passed": hit_passed}


def summarize(pairs):
    result = totals(pairs)
    for field in ("operation", "selection"):
        result[field] = {v: totals([p for p in pairs if p[field] == v]) for v in sorted({p[field] for p in pairs})}
    return result


@contextmanager
def serve(config, http=False):
    """Exercise the same web app in-process or with an isolated loopback server."""
    from health_agent.web import create_app

    app = create_app(config)
    if not http:
        from fastapi.testclient import TestClient
        with TestClient(app) as client:
            yield client
        return

    import socket
    import time
    from threading import Thread
    import httpx
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", proxy_headers=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Local chat server failed to start")
                time.sleep(0.02)
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=90) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def run(directory, output, model=None, *, http=False, local_intent=False, feedback=True):
    from health_agent.web import WebConfig, _web_intent

    intent = None
    if local_intent:
        options = argparse.Namespace(intent_base=None, intent_adapter=None, intent_closed_choice=False,
                                     intent_examples=None, no_intent_model=False)
        intent = _web_intent(options, argparse.ArgumentParser())
        if not intent:
            raise ValueError("This run requires the local MLX intent model and adapter")
    if directory.is_relative_to(ROOT) or output.is_relative_to(ROOT):
        raise ValueError("Use a directory outside the checkout")
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if sha((ROOT / "examples/google_pha/summary.csv").read_bytes()) != manifest["calendar_sha256"]:
        raise ValueError("Google PHA checksum mismatch")
    meter = Meter(model, output) if model is not None else None
    with TemporaryDirectory(prefix="qibu-benchmark-") as tmp:
        home = Path(tmp) / "evolved"
        config = WebConfig(qibu_dir=home, skill_model=meter, intent_model=intent)
        with serve(config, http) as client:
            session = post(client, "conversations")["id"]
            initial = learning(client, session)
            if initial.get("ai", {}).get("enabled") or initial["rules"]:
                raise AssertionError("Expected a blank profile with AI disabled")
            discovery, failures = discover(client, cases_for(directory, "discovery"), feedback=feedback)
            save(output / "discovery-results.json", discovery)
            summary = {"http": http, "feedback_allowed": feedback, "local_intent": local_intent,
                       "discovery": discovery["summary"], "manifest_sha256": sha((directory / "manifest.json").read_bytes())}
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            if meter is None:
                save(output / "summary.json", summary)
                return summary
            trials = train(client, meter, session, failures, output)
            frozen = learning(client, session, "pause")
            skills = active_skills(home)
            snapshot = {"version": frozen["version"], "rules": frozen["rules"], "skills": skills}
            save(output / "freeze.json", snapshot)
            summary.update(meter=meter.report(), trials=dict(Counter(t["status"] for t in trials)),
                           automatic_requests=sum(t.get("auto_requests", 0) for t in trials),
                           feedback_requests=sum(t.get("feedback_requests", 0) for t in trials),
                           feedback_submitted=sum("correction" in t for t in trials),
                           active_skills=len(skills), freeze_sha256=sha((output / "freeze.json").read_bytes()))
            save(output / "summary.json", summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            with serve(WebConfig(qibu_dir=Path(tmp) / "baseline", intent_model=intent), http) as baseline:
                control = post(baseline, "conversations")["id"]
                control_state = learning(baseline, control, "pause")
                if control_state["rules"]:
                    raise AssertionError("Baseline contains learned rules")
                for split in ("validation", "test"):
                    pairs = compare(baseline, client, cases_for(directory, split))
                    if (learning(client, session)["version"] != frozen["version"] or active_skills(home) != skills
                            or learning(baseline, control)["version"] != control_state["version"]):
                        raise AssertionError("Learning changed during frozen evaluation")
                    save(output / f"{split}-pairs.json", pairs)
                    summary[split] = summarize(pairs)
                    save(output / "summary.json", summary)
                    print(split, totals(pairs), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path, help="Directory containing the frozen manifest")
    parser.add_argument("--output", type=Path, help="New output directory (default: timestamped subdirectory)")
    parser.add_argument("--http", action="store_true", help="Use real isolated Uvicorn loopback servers")
    parser.add_argument("--local-intent", action="store_true", help="Load the same MLX intent adapter as Qibu")
    parser.add_argument("--no-feedback", action="store_true", help="Never construct or submit a labeled correction")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--discover-only", action="store_true")
    mode.add_argument("--replay", type=Path, help="Results directory of an earlier live run")
    args = parser.parse_args()
    model = None
    if args.replay:
        model = Replay(args.replay)
    elif not args.discover_only:
        from health_agent.model import DeepSeekWorkflow
        model = DeepSeekWorkflow.prompt()
    directory = args.dir.resolve()
    output = (args.output or directory / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")).resolve()
    print(f"Results: {output}", flush=True)
    run(directory, output, model, http=args.http, local_intent=args.local_intent, feedback=not args.no_feedback)


if __name__ == "__main__":
    main()
