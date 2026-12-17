"""Prepare Chinese PHIA intent examples locally. The source workbooks are CC BY-NC 4.0."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from .cloud_data import CLOUD_DATA
from .dataset import read_rows, write_jsonl
from health_agent.router import INTENT_CHOICES

OUTPUT = CLOUD_DATA.parent / "phia_zh"
BOOKS = {
    "Objective": "bd11fb80aa8d9f4928e648299d311e45037c81b014b8358d7520cd745c67a770",
    "Open-Ended": "64e42f10f2445c1c0d13766c3b131791e0a424c36179fc1c682de0a62ef2c45b",
}
SOURCE = "PHIA (Mike A. Merrill et al.), CC BY-NC 4.0"
URL = "https://github.com/yahskapar/personal-health-insights-agent"


def questions(directory):
    # Pin the original releases before interpreting Excel row numbers.
    for book, digest in BOOKS.items():
        path = directory / f"{book} Query - PHIA.xlsx"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"PHIA 文件与已核对版本不一致：{path}")
        with zipfile.ZipFile(path) as archive:
            strings = ["".join(s.itertext()) for s in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))]
            sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            for row in sheet.findall(".//{*}row")[1:]:
                number = int(row.get("r"))
                cell = row.find(f"{{*}}c[@r='A{number}']")
                if cell is None or cell.get("t") != "s":
                    continue
                yield book, number, strings[int(cell.find("{*}v").text)].strip()


def _window(q):
    if "today" in q:
        return "今天"
    if "yesterday" in q:
        return "昨天"
    if "week" in q:
        return "过去一周"
    found = re.search(r"(?:past|last) (\d+)", q)
    if found:
        return ("过去" if "past" in q else "最近") + found[1] + "天"
    return ""


_METRIC = (
    (r"resting heart", "静息心率"), (r"variability", "心率变异性"),
    (r"active zone|azm", "活动区间分钟数"), (r"step", "步数"),
    (r"rem\b", "快速眼动睡眠"), (r"awake|wakefulness", "夜间清醒"),
    (r"deep", "深睡"), (r"light", "浅睡"), (r"sleep|slept", "睡眠"),
)
_STAT = (
    (r"standard deviation", "标准差"), (r"median", "中位数"),
    (r"average|mean", "平均值"), (r"maxim|highest|greatest|longest|most", "最高值"),
    (r"minim|lowest|shortest|fewest|least", "最低值"), (r"total|sum", "总和"),
)
_OTHER = re.compile(
    r"\b(?:distance|run\w*|ran|workout\w*|activities|activity|yoga|sw\w+|bik\w+|treadmill|aerobic|hik\w*|"
    r"sport\w*|interval|elliptical|weight\w*|exercis\w*|speed|walks?|walking|elevation|calori\w*|lift\w*|"
    r"when|sessions?|training|times)\b"
)


def objective(english):
    """Only classify simple single-metric questions. Do not infer a saved goal from a threshold."""
    q = english.lower()
    if _OTHER.search(q):
        return None
    window = _window(q)
    metric = next((name for pattern, name in _METRIC if re.search(pattern, q)), None)
    if not metric:
        return None
    if "many days" in q:
        if metric != "睡眠" or "percent" in q:
            return None
        threshold = re.search(r"(\d+|an|one) (?:or more )?(hour|minute)", q)
        if not threshold:
            return None
        number = int(threshold[1]) if threshold[1].isdigit() else 1
        unit = "小时" if threshold[2] == "hour" else "分钟"
        op = next((word for phrase, word in (
            ("or less", "不超过"), ("or more", "至少有"), ("at least", "至少有"),
            ("more than", "超过"), ("less than", "不足"), ("fewer than", "不到"),
        ) if re.search(rf"\b{phrase}\b", q)), "正好是")
        amount = f"{number}{unit}"
        if window in {"昨天", "今天"}:
            return f"{window}我的睡眠时长{op}{amount}吗？", None, None
        text = f"{window}有几天我的睡眠时长{op}{amount}？"
        sensible = 3 <= number <= 12 if unit == "小时" else 180 <= number <= 720
        return text, "sleep-count" if sensible else None, "睡眠时长"
    if re.search(r"than|at least|\d+ (minutes?|hours?)|or less|or more|\d+%", q):
        return None
    stat = next((name for pattern, name in _STAT if re.search(pattern, q)), "")
    if metric in {"深睡", "浅睡", "夜间清醒", "快速眼动睡眠", "睡眠"}:
        metric += "占比" if "percent" in q or "%" in q else "时长"
    if not stat and not re.search(r"how (?:much|long|many)|duration|percentage|what (?:is|was)", q):
        return None
    scope = metric in {"睡眠时长", "步数"}
    family = f"{metric}-{stat or '查询'}" if scope else None
    if window in {"今天", "昨天"} and stat in {"中位数", "标准差", "最高值", "最低值", "平均值"}:
        family = None  # one daily value does not make a meaningful distribution
    if metric == "步数":
        query = {
            "": "我走了多少步", "总和": "我一共走了多少步", "平均值": "我平均每天走多少步",
            "最高值": "走得最多的一天有多少步", "最低值": "走得最少的一天有多少步",
            "中位数": "我的每日步数中位数是多少", "标准差": "每日步数的标准差是多少",
        }[stat]
    elif metric == "睡眠时长":
        unit = "分钟" if "minute" in q else "小时" if "hour" in q else ""
        duration = "多少" + unit if unit else "多久"
        query = {
            "": "我睡了" + duration, "总和": "我总共睡了" + duration, "平均值": "我平均每晚睡" + duration,
            "最高值": "睡得最久的那晚睡了" + duration, "最低值": "睡得最短的那晚睡了" + duration,
            "中位数": "每晚睡眠时长的中位数是" + ("多少" + unit), "标准差": "睡眠时长的标准差是多少" + unit,
        }[stat]
    else:
        query = "我的" + metric + ("的" + stat if stat else "") + "是多少"
    return window + query + "？", family, metric


def translate(questions_en, model):
    import ctranslate2
    import sentencepiece

    translator = ctranslate2.Translator(str(model), device="cpu", compute_type="int8", inter_threads=2, intra_threads=3)
    encoder = sentencepiece.SentencePieceProcessor(model_file=str(model / "source.spm"))
    decoder = sentencepiece.SentencePieceProcessor(model_file=str(model / "target.spm"))
    result = {}
    for start in range(0, len(questions_en), 128):
        batch = questions_en[start:start + 128]
        inputs = [encoder.encode(q, out_type=str) + ["</s>"] for q in batch]
        outputs = translator.translate_batch(inputs, max_batch_size=32, beam_size=3, max_decoding_length=98,
                                             no_repeat_ngram_size=5)
        for q, output in zip(batch, outputs, strict=True):
            result[q] = decoder.decode(output.hypotheses[0]).replace("?", "？")
    return result


def draft(text):
    for old, new in (("运动机", "跑步机"), ("跑步车", "跑步机"), ("运动场", "跑步机"),
                     ("椭圆术", "椭圆机"), ("提升体重", "举重"), ("逃跑", "跑步"),
                     ("采取的步骤", "步数"), ("采取了多少步骤", "走了多少步"),
                     ("标准偏差", "标准差"), ("休息心率", "静息心率"),
                     ("海拔收益", "爬升高度"), ("海拔增益", "爬升高度"), ("椭圆形上", "椭圆机上"),
                     ("活动区分钟", "活动区间分钟"), ("心率变化", "心率变异性"), (",", "，")):
        text = text.replace(old, new)
    return re.sub(r"(?<=[一-龥，]) +(?=[一-龥])", "", text)


def _key(row):
    return tuple(re.sub(r"[\s，。！？,.?!]", "", x)
                 for x in [row["text"], *(x for pair in row["recent"] for x in pair)])


def build(directory, translations, edited, output):
    archive, selected = [], []
    for book, n, en in questions(directory):
        source_id = f"{book}:{n}"
        item = objective(en) if book == "Objective" else None
        text, family, _ = item or (draft(translations[en]), None, None)
        method = "统计问句中文改写" if item else "机器翻译初稿"
        choice = "analyze" if family else None
        if source_id in edited:
            text, choice = edited[source_id]
            if choice is not None and choice not in INTENT_CHOICES:
                raise ValueError(f"无效标签 {source_id}")
            method, family = "中文改写", f"{book}-{n}"
        if not re.search("[一-龥]", text):
            raise ValueError(f"缺少中文译文 {source_id}")
        archive.append(dict(id=source_id, english=en, text=text, method=method, choice=choice))
        if choice:
            selected.append(dict(text=text, choice=choice, source_id=source_id, family=f"phia-{family}",
                                 source=SOURCE, recent=[], scenario=source_id))
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "bilingual.jsonl", archive)
    (output / "NOTICE.txt").write_text(
        f"{SOURCE}\n{URL}\nhttps://creativecommons.org/licenses/by-nc/4.0/\n"
        "仅限非商业使用。原始题目由 PHIA 作者发布。栖步通过机器翻译、中文改写、筛选、去重和意图标注生成衍生语料。"
        "标签未经独立人工复核。未选入训练的机器初译仅供校对。原有栖步训练样本保留原许可。\n", encoding="utf-8")
    splits = {s: [json.loads(line) for line in (CLOUD_DATA / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
              for s in ("train", "valid", "test")}
    used = {_key(row) for rows in [*splits.values(), read_rows("test"), read_rows("valid")] for row in rows}
    extra = []
    for row in selected:
        if _key(row) not in used:
            used.add(_key(row))
            extra.append(row)
    write_jsonl(output / "extra.jsonl", extra)
    splits["train"].extend(extra)
    manifest = {}
    for name, rows in splits.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, rows)
        if name != "train" and path.read_bytes() != (CLOUD_DATA / path.name).read_bytes():
            raise ValueError(f"留出集发生变化：{name}")
        manifest[name] = {
            "rows": len(rows), "dialogues": sum(bool(row["recent"]) for row in rows),
            "families": len({row["family"] for row in rows}), "labels": dict(Counter(row["choice"] for row in rows)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"archive": len(archive), "translations": dict(Counter(row["method"] for row in archive)),
            "new": len(extra), "labels": dict(Counter(row["choice"] for row in extra)), "train": len(splits["train"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="PHIA 原始 Excel 文件所在目录")
    parser.add_argument("--translator", type=Path, help="gaudi/opus-mt-en-zh-ctranslate2 的本地目录")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = OUTPUT / "translations.json"
    if args.translator:
        texts = list(dict.fromkeys(q for _, _, q in questions(args.source)))
        cache.write_text(json.dumps(translate(texts, args.translator), ensure_ascii=False, indent=1), encoding="utf-8")
    if not cache.exists():
        parser.error("首次生成请指定 --translator")
    translations = json.loads(cache.read_text(encoding="utf-8"))
    refined = OUTPUT / "refined.json"
    if refined.exists():
        translations.update(json.loads(refined.read_text(encoding="utf-8")))
    edits = OUTPUT / "edits.json"
    print(build(args.source, translations,
                json.loads(edits.read_text(encoding="utf-8")) if edits.exists() else {}, OUTPUT))
