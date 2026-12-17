"""Parse a quantity only when its unit agrees with the requested measurement."""
import math
import operator
import re

from .periods import _number
from .wearable import METRIC_UNITS

_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?万?|[零一二两三四五六七八九十百千万]+)"
_DURATION = rf"({_NUMBER})\s*分钟"
_UNIT = rf"(?:个?半?小时(?:半|{_NUMBER}分(?:钟)?)?|分钟|步|次/分(?:钟)?|毫秒|bpm|ms)"
_QUANTITY = re.compile(rf"(?<![\d.负−\-])({_NUMBER})\s*({_UNIT})", re.I)
_TESTS = {
    operator.le: ("不超过", "不高于", "最多"), operator.ge: ("至少有", "至少", "不低于", "不少于", "达到", "睡够", "走够"),
    operator.gt: ("高于", "超过", "过了", "大于", "多于"), operator.lt: ("低于", "不足", "不到", "少于", "小于"),
    operator.eq: ("正好是", "正好", "等于"),
}
_COMPARE_TO = {word: test for test, words in _TESTS.items() for word in words}
_THRESHOLD = re.compile(rf"({'|'.join(_COMPARE_TO)})了?\s*({_NUMBER})\s*({_UNIT})", re.I)


def _value(number: str) -> float:
    if number[0].isdigit():
        return float(number.removesuffix("万")) * (10000 if number.endswith("万") else 1)
    return float(_number(number))


def _convert(number: str, unit: str, metric: str) -> float | None:
    value = _value(number)
    if not math.isfinite(value) or value == 0 and number not in {"0", "零"}:
        return None
    expected = METRIC_UNITS.get(metric)
    unit = {"次/分钟": "次/分", "bpm": "次/分", "ms": "毫秒"}.get(unit.lower(), unit)
    if "小时" in unit:
        more = re.search(rf"({_NUMBER})分", unit)
        minutes = _value(more[1]) if more else 0
        if minutes >= 60 or ("半" in unit and more) or more and minutes == 0 and more[1] not in {"0", "零"}:
            return None
        value += 0.5 if "半" in unit else minutes / 60
        unit = "小时"
    if unit == expected:
        return value
    if expected == "小时" and unit == "分钟":
        return value / 60
    if expected == "分钟" and unit == "小时":
        return value * 60
    return None


def count_threshold(text: str, metric: str, values: tuple[float, ...]) -> tuple[str, int] | None:
    match = _THRESHOLD.search(text)
    if not match:
        return None
    comparator, number, unit = match.groups()
    target = _convert(number, unit, metric)
    if target is None:
        return None
    test = _COMPARE_TO[comparator]
    return match[0], sum(test(round(value, 9), round(target, 9)) for value in values)


def goal_value(text: str, metric: str) -> float | None:
    matches = list(_QUANTITY.finditer(text))
    if len(matches) == 2 and re.search(r"从\s*$", text[:matches[0].start()]) and re.fullmatch(
            r"\s*(?:改成|改为|改到|调整到|调整为|调高到|调低到)\s*", text[matches[0].end():matches[1].start()]):
        if _convert(*matches[0].groups(), metric) is None:
            return None
        matches = matches[1:]
    if (len(matches) != 1 or re.search(rf"(?:[负−\-]|{_NUMBER}\s*(?:到|至|或|~))\s*{_NUMBER}", text)
            or re.search(r"[0-9][零一二两三四五六七八九十百千]|[零一二两三四五六七八九十百千万][0-9]", text)):
        return None
    return _convert(*matches[0].groups(), metric)
