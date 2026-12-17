"""Offline check of live DE adaptation. No user DB, network, model, or online credentials."""

import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from health_agent.evidence_sources import EvidenceDocument, EvidenceSources
from health_agent.live_skills import LiveSkills, SkillLedger
from health_agent.measurements import MeasurementReader
from health_agent.skill_evolution import evaluate_de, evaluate_golden, evaluation_summary
from health_agent.skill_experience import pubmed_query_kind
from health_agent.web import WebConfig, create_app

CASES = Path(__file__).resolve().parents[1] / "health_agent/evals/de_skill_cases.json"


class SyntheticPubMed:
    """Use PubMed-shaped identifiers only inside the fixture. No real URLs are opened."""
    web_key = ""

    def pubmed(self, query):
        kind = pubmed_query_kind(query)
        self.calls.append(kind)
        if kind not in self.responses:
            return ()
        title, body = self.responses[kind]
        identifier = {"strict": 1, "broader": 2, "metrics": 3}[kind]
        return (EvidenceDocument("PubMed", title, f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/", body),)

    def medlineplus(self, query):
        return ()


def score(registry):
    return {split: evaluation_summary(evaluate_de(registry, split)) for split in ("dev", "val", "test")} | {
        "golden": evaluation_summary(evaluate_golden(registry))}


def run():
    families = json.loads(CASES.read_text(encoding="utf-8"))
    fixtures = SyntheticPubMed()
    app = create_app(WebConfig(online_evidence=True))
    with (patch.object(EvidenceSources, "from_environment", return_value=fixtures), TestClient(app) as client):
        runtime = app.state.demo

        def ask(family, question):
            fixtures.calls, fixtures.responses = [], family["responses"]
            response = client.post("/api/qibu/chat", json={"session_id": str(uuid4()), "message": question})
            response.raise_for_status()
            return response.json()

        session = client.post("/api/qibu/conversations").json()["id"]
        owner, _ = runtime.memory.identify(client.cookies[runtime.memory.cookie_name])

        def snapshot():
            with runtime.session_store(uuid4(), qibu=True) as store:
                ledger = SkillLedger(store.db, runtime.memory, owner)
                active = LiveSkills(ledger, runtime.skills, MeasurementReader(store), runtime.as_of)
                return active.skills, ledger.status()

        base, _ = snapshot()
        learning = []
        # Exactly two development turns. Freeze learning before scoring any partition.
        for name in ("duration-index-gap", "n3-timing-language"):
            case = next(f for f in families if f["split"] == "dev" and f["id"] == name)
            reply = ask(case, case["questions"][0])
            learning.append(dict(family=name, calls=fixtures.calls, note=reply.get("learning_note"),
                                 recovered=any("直接匹配" in line for line in reply["lines"])))
        active, state = snapshot()
        response = client.post("/api/qibu/learning", json={"session_id": session, "operation": "pause",
                                                           "version": state["version"]})
        response.raise_for_status()
        if response.json()["enabled"]:
            raise RuntimeError("Could not freeze policy")

        # Count only externally matched citations. Local KB background does not
        # count as a PubMed match. Track non-DE turns separately in the denominator.
        def consumer():
            correct, reached, total = 0, 0, 0
            errors = []
            for case in families:
                if case["split"] != "test":
                    continue
                for index, question in enumerate(case["questions"], 1):
                    total += 1
                    answer = ask(case, question)
                    lines = answer["lines"]
                    if (answer["intent"] != "knowledge" or "DE" not in answer["agents"]
                            or len(answer["decision"]["metrics"]) != 2 or not fixtures.calls):
                        actual = "not_joint"
                    else:
                        reached += 1
                        actual = ("direct" if any("直接匹配（PubMed）" in line for line in lines) else
                                  "context" if any("背景资料（PubMed）" in line for line in lines) else "insufficient")
                    if actual == case["expect"] and any("不能据此判断" in line for line in lines):
                        correct += 1
                    else:
                        errors.append(dict(case=f"{case['id']}-{index}", expected=case["expect"], actual=actual))
            return dict(passed=correct, reached=reached, total=total, errors=errors)

        after = consumer()
        # A separate browser gets the same code with no personal overlay and learning disabled.
        client.cookies.clear()
        other_session = client.post("/api/qibu/conversations").json()["id"]
        client.post("/api/qibu/learning", json={"session_id": other_session, "operation": "pause",
                                                 "version": 0}).raise_for_status()
        before = consumer()
        return dict(synthetic=True, dev_turns=learning, rules=state["rules"],
                    component=dict(before=score(base), after=score(active)),
                    chat=dict(before=before, after=after))


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
