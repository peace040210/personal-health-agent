import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from experiments.intent_experiment.phia_data import objective
from health_agent.mlx_intent import IntentExamples, MlxIntent, _apply_qwen_peft
from health_agent.router import INTENT_CHOICES

try:
    from fastapi.testclient import TestClient
    from health_agent.measurements import _metric_summary
    from health_agent.web import WebConfig, create_app
except ImportError:
    TestClient = None


class IntentDataTest(unittest.TestCase):
    def test_threshold_is_not_a_saved_goal(self):
        text, family, _ = objective("How many days in the past 7 days did I sleep for 7 hours or less?")
        self.assertEqual(text, "过去7天有几天我的睡眠时长不超过7小时？")
        self.assertEqual(family, "sleep-count")
        for phrase, op in (("for less than 7 hours", "不足"), ("for more than 7 hours", "超过"),
                           ("for 7 hours or more", "至少有")):
            self.assertEqual(objective(f"How many days did I sleep {phrase}?")[0],
                             f"有几天我的睡眠时长{op}7小时？")
        self.assertIsNone(objective("How many days yesterday did I sleep for exactly 15 hours?")[1])
        self.assertIsNone(objective("What was my maximum heart rate during workouts?"))
        self.assertIsNone(objective("What was my average REM sleep percentage?")[1])
        self.assertIsNone(objective("How many days did I sleep less than 49 minutes?")[1])

    def test_examples_are_bounded_and_never_grant_write_access(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.jsonl"
            path.write_text(json.dumps({"text": "每晚睡眠时长的中位数是多少", "choice": "analyze"}))
            bank = IntentExamples(path)
            prompt = {"text": "每晚睡眠时长的中位数呢", "examples": [("analyze", "查查"), ("explain", "含义")]}
            chosen = bank.augment(prompt)
            self.assertEqual(chosen["examples"], [("analyze", "每晚睡眠时长的中位数是多少"), ("explain", "含义")])
            self.assertEqual(prompt["examples"][0][1], "查查")
            short = {"text": "那个呢", "examples": []}
            self.assertIs(bank.augment(short), short)
            path.write_text(json.dumps({"text": "保存", "choice": "set_goal"}))
            with self.assertRaises(ValueError):
                IntentExamples(path)

    def test_mlx_model_and_inference_share_one_thread_across_requests(self):
        with patch("health_agent.mlx_intent.load_model", side_effect=lambda *_: (threading.get_ident(), None)):
            model = MlxIntent(Path("fake"))
        self.addCleanup(model._worker.shutdown)
        with patch.object(model, "_choose", side_effect=lambda *_: threading.get_ident()):
            with ThreadPoolExecutor(max_workers=2) as requests:
                calls = [requests.submit(model.choose, "", {}, INTENT_CHOICES) for _ in range(3)]
                self.assertEqual([call.result() for call in calls], [model.model] * 3)
        self.assertNotEqual(threading.get_ident(), model.model)

    @unittest.skipUnless(find_spec("mlx_lm"), "requires MLX")
    def test_peft_orientation_and_scaling(self):
        import mlx.core as mx
        import mlx.nn as nn

        attn = SimpleNamespace(q_proj=nn.Linear(8, 4, bias=False), v_proj=nn.Linear(8, 2, bias=False))
        model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)], eval=lambda: None)
        config = dict(peft_type="LORA", target_modules=["v_proj", "q_proj"], layers_to_transform=[0],
                      r=2, lora_alpha=4)
        x = mx.ones((1, 8))
        weights, expected = {}, {}
        for name, width in [("q_proj", 4), ("v_proj", 2)]:
            prefix = f"base_model.model.model.layers.0.self_attn.{name}"
            a = mx.arange(16, dtype=mx.float32).reshape(2, 8)
            b = mx.arange(2 * width, dtype=mx.float32).reshape(width, 2)
            weights[prefix + ".lora_A.weight"] = a
            weights[prefix + ".lora_B.weight"] = b
            expected[name] = getattr(attn, name)(x) + 2 * (x @ a.T @ b.T)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "adapter_config.json").write_text(json.dumps(config))
            mx.save_safetensors(str(path / "adapter_model.safetensors"), weights)
            _apply_qwen_peft(model, path)
            for name, value in expected.items():
                self.assertTrue(mx.allclose(getattr(attn, name)(x), value).item())


class Classifier:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def choose(self, system, body, choices):
        self.calls.append((body, choices))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@unittest.skipUnless(TestClient, "requires the web and test extras")
class IntentWebTest(unittest.TestCase):
    def chat(self, client, sid, text, endpoint="/api/qibu/chat", **kwargs):
        response = client.post(endpoint, json={"session_id": sid, "message": text, **kwargs})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_user_follow_up_reuses_metric_window_and_only_classifies_once(self):
        classifier = Classifier("analyze")
        sid, turn = str(uuid4()), str(uuid4())
        with TestClient(create_app(WebConfig(intent_model=classifier))) as client:
            self.assertTrue(client.get("/api/demo").json()["capabilities"]["intent_model"])
            self.chat(client, sid, "上周的步数")
            status = client.get("/api/qibu/session", params={"session_id": sid}).json()
            self.assertTrue(status["intent_model_configured"])
            self.assertFalse(status["model_configured"])
            result = self.chat(client, sid, "那合计呢", turn_id=turn)
            self.assertEqual(result["title"], "步数合计 58,684 步")
            self.assertEqual(result["understanding"], "intent_model")
            self.assertEqual(result["agents"], ["DS"])
            self.chat(client, sid, "那合计呢", turn_id=turn)
            self.assertEqual(len(classifier.calls), 1)
            body, choices = classifier.calls[0]
            self.assertEqual(choices, INTENT_CHOICES)
            self.assertEqual(body["recent"][0][0], "上周的步数")
            self.chat(client, str(uuid4()), "那合计呢")
            self.assertEqual(len(classifier.calls), 1)

    def test_phia_statistics_use_observations(self):
        text = "过去7天有几天我的睡眠时长不超过7小时？"
        self.assertEqual(_metric_summary("sleep_hours", text, (6., 7., 8.)), "睡眠时长不超过7小时的有 2 天")
        self.assertEqual(_metric_summary("steps", "中位数呢", (100, 200, 600)), "步数中位数 200 步")
        self.assertEqual(_metric_summary("steps", "标准差呢", (100, 200)), "步数总体标准差 50 步")

    def test_model_choices_reach_specialists_without_a_second_classification(self):
        classifier = Classifier(None)
        with TestClient(create_app(WebConfig(intent_model=classifier))) as client:
            for label, message, agent in [
                ("plan", "给个能塞进午饭后的招", "HC"),
                ("explain", "这几个数字的含义呢", "DE"),
                ("review_goal", "之前约好的数兑现了几成呢", "HC"),
            ]:
                with self.subTest(label=label):
                    sid = str(uuid4())
                    classifier.result = label
                    classifier.calls.clear()
                    self.chat(client, sid, "上周的步数")
                    result = self.chat(client, sid, message)
                    self.assertEqual((result["intent"], result["understanding"]), (label, "intent_model"))
                    self.assertIn(agent, result["agents"])
                    if label == "review_goal":
                        self.assertIn("2024-12-02 至 2024-12-08", result["lines"][0])
                    self.assertEqual(len(classifier.calls), 1)
                    self.assertIsNone(result["draft"])

    def test_rejection_does_not_dispatch_or_write(self):
        classifier = Classifier(None)
        with TestClient(create_app(WebConfig(intent_model=classifier))) as client:
            sid = str(uuid4())
            self.chat(client, sid, "上周步数")
            for label in ["unknown", "set_goal", None, RuntimeError("unavailable")]:
                classifier.result = label
                result = self.chat(client, sid, "那件事呢")
                self.assertEqual(result["intent"], "unknown")
                self.assertEqual(result["agents"], [])
                self.assertIsNone(result["draft"])
            self.assertEqual(len(classifier.calls), 4)

    def test_rules_keep_calendar_extended_metrics_and_confirmation_paths(self):
        classifier = Classifier("plan")
        with TestClient(create_app(WebConfig(intent_model=classifier))) as client:
            sid = str(uuid4())
            self.chat(client, sid, "查查睡眠")
            self.assertIn("当晚睡眠", self.chat(client, sid, "昨天")["title"])
            self.assertIn("深睡", self.chat(client, sid, "那深睡呢")["title"])
            self.assertEqual(self.chat(client, sid, "不用查步数")["agents"], [])
            self.assertEqual(self.chat(client, sid, "我想和你说睡眠的事")["agents"], [])
            self.assertEqual(self.chat(client, sid, "明天再查睡眠")["agents"], [])
            self.assertEqual(self.chat(client, sid, "今天午休十分钟")["draft"]["minutes"], 10)
            self.assertEqual(classifier.calls, [])

    def test_workbench_reports_actual_classifier_output(self):
        classifier = Classifier("plan")
        with TestClient(create_app(WebConfig(intent_model=classifier))) as client:
            result = self.chat(client, str(uuid4()), "步数给个能坚持的招", "/api/chat")
            self.assertEqual(result["details"]["route"]["model_choices"], ["plan"])
            self.assertEqual(result["details"]["workflow"]["main_agent"], "HC")
            idle = self.chat(client, str(uuid4()), "我想和你说睡眠的事", "/api/chat")
            self.assertEqual(idle["details"]["trace"], [])
            self.assertEqual(len(classifier.calls), 1)
            classifier.result = "unknown"
            rejected = self.chat(client, str(uuid4()), "我想提一下步数", "/api/chat")
            self.assertEqual(rejected["details"]["route"]["model_choices"], ["unknown"])
            self.assertEqual(rejected["details"]["trace"], [])


if __name__ == "__main__":
    unittest.main()
