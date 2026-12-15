import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import closing
from datetime import date
from pathlib import Path
from uuid import uuid4

from health_agent.domain import Metric, Window
from health_agent.store import Store

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

if TestClient is not None:
    from health_agent.web import WebConfig, create_app


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "examples" / "google_pha" / "summary.csv"


def day(value: str) -> Window:
    parsed = date.fromisoformat(value)
    return Window(parsed, parsed)


def apple_health_export() -> str:
    rows = [
        ("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepCore",
         "2024-12-14 23:30:00 +0800", "2024-12-15 01:00:00 +0800"),
        ("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepDeep",
         "2024-12-15 01:00:00 +0800", "2024-12-15 02:30:00 +0800"),
        ("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepREM",
         "2024-12-15 02:30:00 +0800", "2024-12-15 03:30:00 +0800"),
        ("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAwake",
         "2024-12-15 03:30:00 +0800", "2024-12-15 03:45:00 +0800"),
        ("HKQuantityTypeIdentifierRestingHeartRate", "60",
         "2024-12-14 07:00:00 +0800", "2024-12-14 07:00:00 +0800"),
        ("HKQuantityTypeIdentifierRestingHeartRate", "64",
         "2024-12-14 08:00:00 +0800", "2024-12-14 08:00:00 +0800"),
        ("HKQuantityTypeIdentifierHeartRateVariabilitySDNN", "40",
         "2024-12-14 07:00:00 +0800", "2024-12-14 07:00:00 +0800"),
        ("HKQuantityTypeIdentifierHeartRateVariabilitySDNN", "44",
         "2024-12-14 23:00:00 +0800", "2024-12-14 23:00:00 +0800"),
        ("HKQuantityTypeIdentifierAppleExerciseTime", "10",
         "2024-12-14 09:00:00 +0800", "2024-12-14 09:10:00 +0800"),
        ("HKQuantityTypeIdentifierAppleExerciseTime", "20",
         "2024-12-14 18:00:00 +0800", "2024-12-14 18:20:00 +0800"),
    ]
    units = {
        "HKQuantityTypeIdentifierRestingHeartRate": "count/min",
        "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "ms",
        "HKQuantityTypeIdentifierAppleExerciseTime": "min",
    }
    records = []
    for kind, value, start, end in rows:
        unit = f' unit="{units[kind]}"' if kind in units else ""
        records.append(
            f'<Record type="{kind}" sourceName="Apple Watch" '
            'device="&lt;&lt;HKDevice: 0x1, name:Apple Watch, manufacturer:Apple Inc.&gt;&gt;" '
            f'value="{value}" startDate="{start}" endDate="{end}"{unit}/>'
        )
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<HealthData locale="zh_CN">\n' + "\n".join(records) + "\n</HealthData>\n")


def apple_record(kind: str, value: str, start: str, end: str, *, source: str = "Apple Watch",
                 unit: str | None = None) -> str:
    unit_attribute = f' unit="{unit}"' if unit else ""
    return (
        f'<Record type="{kind}" sourceName="{source}" value="{value}" '
        f'startDate="{start}" endDate="{end}"{unit_attribute}/>'
    )


class WearableCsvTest(unittest.TestCase):
    def test_synthetic_wearable_fields_and_reimport_are_idempotent(self):
        with closing(Store(":memory:")) as store:
            store.import_csv(
                SUMMARY, source="Google PHA 合成样例", device="合成数据",
                timezone="Asia/Shanghai", synced_at="2026-12-15T00:00:00+00:00",
            )
            night = day("2024-12-14")
            expected = {
                "rem_sleep_hours": 91 / 60,
                "light_sleep_hours": 217 / 60,
                "awake_minutes": 12,
                "resting_hr_bpm": 66.2,
                "hrv_ms": 34.6,
                "active_minutes": 26,
            }
            for metric, value in expected.items():
                with self.subTest(metric=metric):
                    self.assertAlmostEqual(store.wearable_records(metric, night)[0]["value"], value)

            provenance = store.wearable_provenance("rem_sleep_hours", night)
            self.assertEqual(provenance["sources"], ["Google PHA 合成样例"])
            self.assertEqual(provenance["devices"], ["合成数据"])
            self.assertEqual(provenance["timezones"], ["Asia/Shanghai"])
            self.assertEqual(provenance["synced_at"], "2026-12-15T00:00:00+00:00")
            self.assertEqual(provenance["recorded_start"], "2024-12-14T23:07:00")
            self.assertEqual(provenance["recorded_end"], "2024-12-15T05:42:00")

            self.assertEqual(store.wearable_records("resting_hr_bpm", day("2024-12-04")), [])
            self.assertEqual(store.wearable_records("hrv_ms", day("2024-12-07")), [])
            self.assertFalse(store.wearable_provenance("resting_hr_bpm", day("2024-12-04"))["in_window"])

            before = store.db.execute("SELECT COUNT(*) FROM wearable_metrics").fetchone()[0]
            store.import_csv(
                SUMMARY, source="Google PHA 合成样例", device="合成数据",
                timezone="Asia/Shanghai", synced_at="2026-12-15T00:01:00+00:00",
            )
            after = store.db.execute("SELECT COUNT(*) FROM wearable_metrics").fetchone()[0]
            self.assertEqual(before, after)
            self.assertEqual(after, 3242)
            self.assertEqual(store.wearable_records("resting_hr_bpm", night)[0]["value"], 66.2)

    def test_bed_time_defines_the_sleep_day_and_wear_minutes_is_optional(self):
        with tempfile.TemporaryDirectory() as directory, closing(Store(":memory:")) as store:
            path = Path(directory) / "sleep.csv"
            path.write_text(
                "date,sleep_hours,steps,bed_time,wake_up_time,deep_sleep_minutes,"
                "rem_sleep_minutes,wear_minutes\n"
                "2024-12-15,7.0,100,2024-12-14 23:30:00,2024-12-15 06:30:00,60,90,420\n",
                encoding="utf-8",
            )
            store.import_csv(path, source="manual", device="Fitbit", timezone="Asia/Shanghai",
                             synced_at="2026-12-15T05:00:00+00:00")
            previous_night = day("2024-12-14")
            self.assertAlmostEqual(store.wearable_records("deep_sleep_hours", previous_night)[0]["value"], 1.0)
            self.assertAlmostEqual(store.wearable_records("rem_sleep_hours", previous_night)[0]["value"], 1.5)
            self.assertEqual(store.wearable_records("rem_sleep_hours", day("2024-12-15")), [])
            self.assertEqual(store.wearable_records("wear_minutes", day("2024-12-15"))[0]["value"], 420)
            provenance = store.wearable_provenance("rem_sleep_hours", previous_night)
            self.assertEqual(provenance["recorded_start"], "2024-12-14T23:30:00")
            self.assertEqual(provenance["recorded_end"], "2024-12-15T06:30:00")


class WearableAppleHealthTest(unittest.TestCase):
    def test_apple_health_xml_and_zip_aggregate_once_and_assign_sleep_day(self):
        with tempfile.TemporaryDirectory() as directory, closing(Store(":memory:")) as store:
            xml = Path(directory) / "export.xml"
            xml.write_text(apple_health_export(), encoding="utf-8")
            archive = Path(directory) / "export.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("apple_health_export/export.xml", apple_health_export())

            result = store.import_apple_health(xml, synced_at="2026-12-15T04:00:00+00:00")
            self.assertEqual((result["days"], result["records"]), (1, 10))
            night = day("2024-12-14")
            self.assertAlmostEqual(store.wearable_records("sleep_hours", night)[0]["value"], 4.0)
            self.assertAlmostEqual(store.wearable_records("deep_sleep_hours", night)[0]["value"], 1.5)
            self.assertAlmostEqual(store.wearable_records("rem_sleep_hours", night)[0]["value"], 1.0)
            self.assertAlmostEqual(store.wearable_records("light_sleep_hours", night)[0]["value"], 1.5)
            self.assertEqual(store.wearable_records("awake_minutes", night)[0]["value"], 15)
            self.assertEqual(store.wearable_records("resting_hr_bpm", night)[0]["value"], 62)
            self.assertEqual(store.wearable_records("hrv_ms", night)[0]["value"], 42)
            self.assertEqual(store.wearable_records("active_minutes", night)[0]["value"], 30)
            self.assertEqual(store.wearable_records("wear_minutes", night), [])
            self.assertEqual(store.wearable_records("rem_sleep_hours", day("2024-12-15")), [])
            self.assertEqual(store.last_observation(Metric.SLEEP, date.max), date(2024, 12, 14))
            provenance = store.wearable_provenance("rem_sleep_hours", night)
            self.assertEqual(provenance["sources"], ["Apple Watch"])
            self.assertEqual(provenance["devices"], ["Apple Watch"])
            self.assertEqual(provenance["timezones"], ["+08:00"])
            self.assertEqual(provenance["recorded_start"], "2024-12-15T02:30:00+08:00")
            self.assertEqual(provenance["recorded_end"], "2024-12-15T03:30:00+08:00")

            before = store.db.execute("SELECT COUNT(*) FROM wearable_metrics").fetchone()[0]
            repeated = store.import_apple_health(archive, synced_at="2026-12-15T04:01:00+00:00")
            after = store.db.execute("SELECT COUNT(*) FROM wearable_metrics").fetchone()[0]
            self.assertEqual(before, after)
            self.assertEqual(repeated["days"], 1)
            self.assertEqual(store.wearable_records("rem_sleep_hours", night)[0]["value"], 1.0)

    def test_overlapping_sleep_intervals_are_counted_once(self):
        records = [
            apple_record("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleep",
                         "2024-12-14 23:00:00 +0800", "2024-12-15 07:00:00 +0800"),
            apple_record("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepDeep",
                         "2024-12-15 01:00:00 +0800", "2024-12-15 02:00:00 +0800"),
        ]
        with tempfile.TemporaryDirectory() as directory, closing(Store(":memory:")) as store:
            xml = Path(directory) / "export.xml"
            xml.write_text("<HealthData>" + "".join(records) + "</HealthData>", encoding="utf-8")
            store.import_apple_health(xml)
            night = day("2024-12-14")
            self.assertAlmostEqual(store.wearable_records("sleep_hours", night)[0]["value"], 8.0)
            self.assertAlmostEqual(store.wearable_records("deep_sleep_hours", night)[0]["value"], 1.0)

    def test_sleep_stages_use_one_source_per_day(self):
        records = [
            apple_record("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepCore",
                         "2024-12-14 23:00:00 +0800", "2024-12-15 00:00:00 +0800", source="A Watch"),
            apple_record("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepCore",
                         "2024-12-15 00:00:00 +0800", "2024-12-15 01:00:00 +0800", source="A Watch"),
            apple_record("HKCategoryTypeIdentifierSleepAnalysis", "HKCategoryValueSleepAnalysisAsleepDeep",
                         "2024-12-15 01:00:00 +0800", "2024-12-15 03:00:00 +0800", source="B App"),
        ]
        with tempfile.TemporaryDirectory() as directory, closing(Store(":memory:")) as store:
            xml = Path(directory) / "export.xml"
            xml.write_text("<HealthData>" + "".join(records) + "</HealthData>", encoding="utf-8")
            store.import_apple_health(xml)
            night = day("2024-12-14")
            rows = [row for metric in ("sleep_hours", "light_sleep_hours", "deep_sleep_hours")
                    for row in store.wearable_records(metric, night)]
            self.assertTrue(rows)
            self.assertEqual({row["source"] for row in rows}, {"A Watch"})
            self.assertEqual(store.wearable_records("deep_sleep_hours", night), [])
            self.assertAlmostEqual(store.wearable_records("light_sleep_hours", night)[0]["value"], 2.0)

    def test_apple_values_and_units_are_validated(self):
        with tempfile.TemporaryDirectory() as directory, closing(Store(":memory:")) as store:
            path = Path(directory) / "export.xml"
            path.write_text(
                "<HealthData>" + apple_record(
                    "HKQuantityTypeIdentifierRestingHeartRate", "999",
                    "2024-12-14 07:00:00 +0800", "2024-12-14 07:00:00 +0800", unit="count/min",
                ) + "</HealthData>",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "超出有效范围"):
                store.import_apple_health(path)
            path.write_text(
                "<HealthData>" + apple_record(
                    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN", "42",
                    "2024-12-14 07:00:00 +0800", "2024-12-14 07:00:00 +0800", unit="bogus",
                ) + "</HealthData>",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "单位"):
                store.import_apple_health(path)

    def test_damaged_zip_is_reported_as_value_error(self):
        with tempfile.TemporaryDirectory() as directory, closing(Store(":memory:")) as store:
            path = Path(directory) / "broken.zip"
            path.write_bytes(b"not a zip archive")
            with self.assertRaisesRegex(ValueError, "压缩包"):
                store.import_apple_health(path)

    @unittest.skipUnless(TestClient is not None, "requires the web and test extras")
    def test_apple_health_seed_reaches_the_qibu_answer_with_source(self):
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory) / "export.xml"
            database = Path(directory) / "wearable.sqlite3"
            export.write_text(apple_health_export(), encoding="utf-8")
            with closing(Store(database)) as store:
                store.import_apple_health(export, synced_at="2026-12-15T04:00:00+00:00")
            with TestClient(create_app(WebConfig(qibu_seed_db=database))) as client:
                session = str(uuid4())
                response = client.post("/api/qibu/chat", json={
                    "session_id": session, "message": "2024-12-14 的静息心率",
                }).json()
                self.assertEqual(response["title"], "2024-12-14 静息心率 62.0 次/分")
                text = "\n".join(response["lines"])
                self.assertIn("来源：Apple Watch", text)
                self.assertIn("设备：Apple Watch", text)
                self.assertIn("时区：+08:00", text)
                self.assertIn("最后同步：2026-12-15T04:00:00+00:00", text)
                self.assertIn("原始记录：2024-12-14", text)
                self.assertTrue(response["data_source"]["in_window"])
                sleep = client.post("/api/qibu/chat", json={
                    "session_id": session, "message": "2024-12-14 睡了多久",
                }).json()
                self.assertEqual(sleep["title"], "当晚睡眠 4 小时")

    def test_apple_health_cli_import(self):
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory) / "export.xml"
            database = Path(directory) / "wearable.sqlite3"
            export.write_text(apple_health_export(), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "health_agent", "--db", str(database),
                 "import-apple-health", str(export)],
                cwd=ROOT, capture_output=True, text=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["days"], 1)
            self.assertIn("Apple Watch", completed.stdout)


@unittest.skipUnless(TestClient is not None, "requires the web and test extras")
class WearableQibuTest(unittest.TestCase):
    def test_qibu_answers_new_metrics_with_provenance_and_missing_is_not_zero(self):
        with TestClient(create_app()) as client:
            session = str(uuid4())

            def chat(message: str) -> dict:
                response = client.post("/api/qibu/chat", json={"session_id": session, "message": message})
                self.assertEqual(response.status_code, 200)
                return response.json()

            reply = chat("2024-12-14 的静息心率")
            self.assertEqual(reply["title"], "2024-12-14 静息心率 66.2 次/分")
            text = "\n".join(reply["lines"])
            self.assertIn("来源：Google PHA 合成样例", text)
            self.assertIn("设备：合成数据", text)
            self.assertIn("时区：Asia/Shanghai", text)
            self.assertIn("最后同步：", text)
            self.assertIn("原始记录：2024-12-14", text)
            self.assertTrue(reply["data_source"]["in_window"])

            self.assertEqual(chat("2024-12-14 的 HRV")["title"], "2024-12-14 HRV 34.6 毫秒")
            self.assertEqual(chat("2024-12-14 活动分钟")["title"], "2024-12-14 活动分钟 26 分钟")
            self.assertEqual(chat("2024-12-14 快速眼动睡眠有多久")["title"],
                             "当晚快速眼动睡眠 1 小时 31 分")

            missing = chat("2024-12-04 的静息心率")
            self.assertEqual(missing["title"], "这个日期范围没有相关记录")
            self.assertIn("不能当作 0", "\n".join(missing["lines"]))
            self.assertIn("最后同步：", "\n".join(missing["lines"]))
            self.assertFalse(missing["data_source"]["in_window"])
            missing_hrv = chat("2024-12-07 HRV")
            self.assertEqual(missing_hrv["title"], "这个日期范围没有相关记录")

            stages = chat("2024-12-14 睡眠分期")
            self.assertEqual(stages["title"], "当晚睡眠分期")
            text = "\n".join(stages["lines"])
            for label in ("深睡", "快速眼动睡眠", "浅睡", "睡眠期间清醒"):
                self.assertIn(label, text)

    def test_ambiguous_heart_rate_does_not_inherit_a_previous_metric(self):
        with TestClient(create_app()) as client:
            session = str(uuid4())

            def chat(message: str) -> dict:
                return client.post("/api/qibu/chat", json={"session_id": session, "message": message}).json()

            self.assertEqual(chat("2024-12-14 睡了多久")["title"], "当晚睡眠 6 小时 35 分")
            ambiguous = chat("心率呢")
            self.assertIn("静息心率", ambiguous["title"])
            self.assertNotIn("睡眠", ambiguous["title"])
            restored = chat("那静息心率呢")
            self.assertEqual(restored["title"], "2024-12-14 静息心率 66.2 次/分")

    def test_sleep_stage_definition_stays_a_knowledge_question(self):
        with TestClient(create_app()) as client:
            reply = client.post("/api/qibu/chat", json={
                "session_id": str(uuid4()), "message": "什么是睡眠分期",
            }).json()
            self.assertEqual(reply["intent"], "knowledge")
            self.assertEqual(reply["agents"], ["DE"])
            self.assertNotEqual(reply["title"], "这个问题缺少可核实的资料")


if __name__ == "__main__":
    unittest.main()
