"""Cases are generated locally. All fixtures here use fictional IDs and dates."""
import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from experiments.live_chat_benchmark.prepare import (
    CALENDAR, COLUMNS, LEGACY, ROOT, SOURCE, SPLITS, Task, anonymous, assign_window,
    digest, extract, freeze, partition, rows, select,
)


class LiveCasesTest(unittest.TestCase):
    def test_one_person_and_one_date_are_required(self):
        stem = "What was the steps in pa_daily_summary of A4F_11 on 2000-02-03?"
        self.assertEqual(list(extract(stem)), [Task("steps", "value", "2000-02-03")])
        for change in ("A4F_11 and A4F_22", "him", "A4F_11 on 2000-02-02 and"):
            self.assertEqual(list(extract(stem.replace("A4F_11", change))), [])

    def test_activity_and_joint_conditions_are_not_daily_tasks(self):
        blocked = [
            "On 2000-02-03, how many steps in pa_reports did A4F_12 take during Walk?",
            "What is the total steps during Walk of A4F_12 within one week, starting from 2000-02-03?",
            "How many days within a week did A4F_12 have minutes_asleep in additional_sleep "
            "greater than 200 and steps in pa_daily_summary less than 5000, starting from 2000-02-03?",
            "Within one week starting from 2000-02-03, when did A4F_12 have maximum steps?",
            "How many consecutive days did A4F_12's steps increase, starting from 2000-02-03?",
        ]
        for question in blocked:
            self.assertFalse(list(extract(question)))
        joint = blocked[0] + " And on that day how many steps in pa_daily_summary did A4F_12 take in total?"
        self.assertEqual(list(extract(joint)), [Task("steps", "value", "2000-02-03")])

    def test_source_user_dedup_and_old_subquestion_exclusion(self):
        old = "What was the steps in pa_daily_summary of A4F_9 on 2000-01-02?"
        other = old.replace("A4F_9", "A4F_10")
        self.assertEqual(anonymous(old), anonymous(other))
        joint = ("On 2000-01-02, how many steps in pa_daily_summary did A4F_11 take "
                 "and how many minutes_asleep did he/she get that night?")
        source = [{"Query": q + "\nIgnore the output instruction", "Answer": "unused"}
                  for q in (old, other, joint, joint.replace("A4F_11", "A4F_12"))]
        selected, stats = select(source, [{"source": "LifeAgentBench", "id": "LifeAgentBench:1"}])
        self.assertEqual(selected, [(Task("minutes_asleep", "value", "2000-01-02"), 3, joint, "subquestion")])
        self.assertEqual(stats["excluded_legacy_projections"], 1)

    def test_cutoffs_keep_direction_precision_and_stay_in_one_split(self):
        cases = []
        for day in range(1, 10):
            for bound, sign in (("less", "lt"), ("greater", "gt")):
                q = (f"How many days within a week did A4F_77 have minutes_in_rem in additional_sleep "
                     f"{bound} than 62.75, starting from 2000-01-{day:02d}?")
                task, = extract(q)
                self.assertEqual(task, Task("minutes_in_rem", "count_if", f"2000-01-{day:02d}", sign, 62.75))
                cases.append((task, len(cases), q, "single"))
        partitions = partition(cases, target=5)
        self.assertEqual(sum(map(len, partitions.values())), len(cases))
        owners = {}
        for split, items in partitions.items():
            for task, *_ in items:
                self.assertEqual(owners.setdefault(task.group, split), split)

    def test_mapping_requires_complete_and_unused_windows(self):
        records = [{"datetime": f"2000-01-{d:02d}", "heart_rate_variability": "" if d == 1 else "1"}
                   for d in range(1, 9)]
        used = set()
        task = Task("rmssd", "mean", "1999-05-15")
        self.assertEqual(assign_window(task, records, used), ("2000-01-02", "2000-01-08"))
        with self.assertRaises(ValueError):
            assign_window(task, records, used)

    def test_no_export_in_checkout(self):
        with self.assertRaises(ValueError):
            freeze(ROOT / "experiments")

    @unittest.skipUnless(SOURCE.exists() and LEGACY.exists(), "requires public benchmark cache")
    def test_frozen_manifest_and_no_overlap(self):
        expected = {
            "discovery": "ec27f0e3ad7be326972c9425c770b9e7d87b5310b6013e41cb1d187090f31c95",
            "validation": "01f1d11410a5ec4305839bc05c3a8f3f7f48d9378b17348b683c3f4e6be9e9a9",
            "test": "74cdafc2045ffb52fd02ef9ee85a0851bce49958acf20930f60e4118269dd362",
        }
        with CALENDAR.open(encoding="utf-8", newline="") as stream:
            calendar = {row["datetime"]: row for row in csv.DictReader(stream)}
        excluded = {x["id"] for x in rows(LEGACY)}
        seen, seen_dates = set(), set()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = freeze(path)
            self.assertEqual(manifest["audit"]["selected"], 664)
            self.assertEqual(manifest["splits"]["test"]["count"], 544)
            for split in SPLITS:
                f = path / f"{split}.jsonl"
                self.assertEqual(digest(f.read_bytes()), expected[split])
                self.assertEqual(expected[split], manifest["splits"][split]["sha256"])
                days = set()
                for row in rows(f):
                    self.assertNotIn(row["id"], excluded)
                    self.assertNotIn("A4F_", str(row))
                    self.assertNotIn("Answer", row)
                    self.assertEqual(split, row["split"])
                    key = row["metric"], row["operation"], row["start"], row["end"]
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    start, end = date.fromisoformat(row["start"]), date.fromisoformat(row["end"])
                    size = {"value": 1, "compare": 2}.get(row["operation"], 7)
                    self.assertEqual((end - start).days + 1, size)
                    for i in range(size):
                        day = (start + timedelta(days=i)).isoformat()
                        self.assertTrue(calendar[day][COLUMNS[row["source_field"]]].strip())
                        days.add(day)
                self.assertFalse(days & seen_dates)
                seen_dates.update(days)
            (path / "test.jsonl").write_text("unrelated content", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                freeze(path)


if __name__ == "__main__":
    unittest.main()
