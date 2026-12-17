"""Per-browser Qibu skills learned from actual turns. The workbench never writes here."""

import hashlib
import hmac
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone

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

    def __init__(self, db: sqlite3.Connection, memory: QibuMemory, owner: str):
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

    def status(self) -> dict:
        version, enabled, failures = self.state()
        rules = [item.label for item in self.rules()]
        recent = [{"summary": summary, "at": at} for summary, at in self.db.execute("""
            SELECT summary, at FROM account.learning_event WHERE owner=? ORDER BY id DESC LIMIT 8
        """, (self.owner,))]
        return dict(version=version, enabled=enabled, failures=failures, rules=rules, recent=recent,
                    can_rollback=bool(rules))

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
            if operation == "rollback":
                deleted = self.db.execute("""DELETE FROM account.learning_rule WHERE owner=? AND version=(
                    SELECT MAX(version) FROM account.learning_rule WHERE owner=?)""", (self.owner, self.owner))
                if not deleted.rowcount:
                    raise LearningConflict("没有可以撤销的规则。")
                summary = "已撤销最近一条规则，并暂停学习。"
            elif operation in {"pause", "resume"}:
                if enabled == (operation == "resume"):
                    return self.status()
                summary = "已暂停学习，保留当前规则。" if enabled else "已恢复学习。"
            else:
                raise LearningConflict("未知操作。")
            self.db.execute("""
                INSERT INTO account.learning_state(owner, version, enabled) VALUES (?, ?, ?)
                ON CONFLICT(owner) DO UPDATE SET version=excluded.version, enabled=excluded.enabled
            """, (self.owner, current + 1, operation == "resume"))
            self._event(summary)
            return self.status()

    def save(self, version: int, summary: str, rule: Rule | None, *, failed: bool):
        current, enabled, _ = self.state()
        if not enabled or current != version:
            raise LearningConflict("学习状态已经变化，本次未更新。")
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

    def _correction(self, message, offer, metric):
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
        label = options[metric]
        self.rule = Rule("metric", self.ledger.signature(noun), metric, f"第 {self.version + 1} 版确认的说法用于查询{label}")
        self.note = f"已按原日期核对{label}记录。下次用这个说法查其他日期时，会重新查数。"
        return replace(decision, source="user_correction")

    def repair(self, turn_id: str, metric: str, encode) -> dict:
        with self.ledger.write():
            latest, message, old = self.last_turn()
            if not latest or latest != turn_id:
                raise LearningConflict("只能纠正当前会话最后一条待澄清的问题。")
            if old.get("correction") == metric:
                return {"reply": old, "learning": self.ledger.status()}
            decision = self._correction(message, old.get("repair"), metric)
            reply, state = self.reader.read(decision, message)
            answer = encode(replace(reply, decision=decision, intent=decision.intent.value, understanding=decision.source))
            answer.update(learning_note=self.note, correction=metric)
            self.ledger.save(self.version, self.note, self.rule, failed=False)
            self.db.execute("UPDATE qibu_history SET reply=? WHERE turn_id=?", (json.dumps(answer), latest))
            self.db.execute("INSERT OR REPLACE INTO qibu_context VALUES (1, ?)", (json.dumps(state),))
            return {"reply": answer, "learning": self.ledger.status()}

    def independent_question(self, text: str) -> bool:
        # A standalone foreign term or a confirmed nickname must not silently inherit
        # an unrelated previous metric. Ordinary followups keep their normal context.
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

    def adapt(self, route: Route, text: str, evidence: EvidenceResearch) -> tuple[Route, Reply | None]:
        d = route.decision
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
                    correction = self._correction(message, offer, d.metric)
                except LearningConflict:
                    return route, None
                if correction.windows == d.windows and correction.operation == d.operation:
                    return Route(decision=correction), None
                self.rule, self.note = None, ""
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
            self.ledger.save(self.version, self.note, self.rule, failed=self.failure)
        if self.note:
            answer["learning_note"] = self.note
        if self.offer:
            answer["title"] = "你想查哪个指标？"
            answer["repair"] = {**self.offer, "turn_id": turn_id}
