import json
import sqlite3
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.validation_benchmark.run import aggregate, observations, populate, run
from health_agent.domain import Window
from health_agent.ds_sandbox import PythonSandbox


class ValidationBenchmarkTests(unittest.TestCase):
    def test_independent_threshold_math(self):
        samples = [(i, i * 1000, i * 60) for i in range(5)]
        median = aggregate(samples, None)
        self.assertEqual(median, dict(paired_days=5, step_cutoff=2000, high_days=2, other_days=3,
                                      high_mean_hours=3.5, other_mean_hours=1.0, difference_hours=2.5))
        goal = aggregate(samples, 2000)
        self.assertEqual(goal["high_days"], 3)
        self.assertEqual(goal["high_mean_hours"], 3.0)
        self.assertEqual(aggregate(samples, None, invert_boundary=True), goal)

    def test_raw_minute_join_includes_late_reported_sleep_and_omits_missing(self):
        rows = [
            dict(datetime="2024-01-01", steps="0", bed_time="", sleep_minutes="", deep_sleep_minutes=""),
            dict(datetime="2024-01-02", steps="9000", bed_time="2024-01-01 23:00:00",
                 sleep_minutes="420", deep_sleep_minutes=""),
            dict(datetime="2024-01-03", steps="", bed_time="2024-01-02 23:00:00",
                 sleep_minutes="450", deep_sleep_minutes="80"),
        ]
        with closing(sqlite3.connect(":memory:")) as db:
            populate(db, rows)
            window = Window(date(2024, 1, 1), date(2024, 1, 2))
            self.assertEqual(observations(db, window, "bedtime_day", "sleep_hours"),
                             [("2024-01-01", 0, 420), ("2024-01-02", 9000, 450)])
            self.assertEqual(observations(db, window, "bedtime_day", "deep_sleep_hours"),
                             [("2024-01-02", 9000, 80)])
            self.assertEqual(observations(db, window, "day", "sleep_hours"), [("2024-01-02", 9000, 420)])

    def test_replay_exercises_verification_and_exposes_aggregate_blind_spot(self):
        with TemporaryDirectory() as folder, patch.object(PythonSandbox, "run", side_effect=AssertionError):
            summary = run(Path(folder))
            with (Path(folder) / "cases.jsonl").open(encoding="utf-8") as handle:
                ids = {(r["variant"], r["start"], r["fault"]) for r in map(json.loads, handle)}
        self.assertEqual(summary["distinct_windows"], 338)
        self.assertEqual(len(ids), 338 * 2 * 9)
        counts = summary["counts"]
        self.assertEqual(counts["all"], {"control_verified": 676, "changed_result_error": 3610,
                                         "equivalent_verified": 1798})
        self.assertEqual(counts["original/wrong_date_key"], {"equivalent_verified": 338})
        self.assertEqual(counts["delayed_gaps/wrong_date_key"], {"changed_result_error": 338})
        self.assertEqual(counts["within_group_swap"], {"equivalent_verified": 676})
        self.assertEqual(sum(summary["changed_with_equal_counts"].values()), 1487)
        self.assertEqual(summary["sign_flips"]["wrong_date_key"], 164)
