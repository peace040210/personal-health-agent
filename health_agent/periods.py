"""Chinese calendar expressions shared by read requests and workflow tasks."""
import re
from datetime import date, timedelta

from .domain import Window

_ABS_DATE = r"(?<!\d)\d{4}-\d{1,2}-\d{1,2}(?!\d)"
_DATE = rf"{_ABS_DATE}|(?<!\d)(?:\d{{4}}年)?\d{{1,2}}[月/]\d{{1,2}}(?:日|号)?"
_WEEK = r"(?:周(?!期)|星期|礼拜)"
_LENGTH = rf"(\d+|[零一二两三四五六七八九十百千]+)\s*(?:个)?(天|晚|日|{_WEEK})"
_WINDOW = re.compile(
    rf"{_DATE}|(?:过去|最近|近|这(?!一[天日]))\s*{_LENGTH}|(?:上上|上|本|这)(?:个)?{_WEEK}(?:[一二三四五六日天末](?!共|均|总|起|周))?"
    r"|上个?月|本月|这个月|昨天|昨日|昨晚|昨夜|今天|今日|今儿|前天|前晚|明天|明早|明晚|后天")
_FROM = re.compile(rf"\s*(?:算起|开始|起)(?:的|连续)?\s*{_LENGTH}")
_PREVIOUS = re.compile(rf"(?:再)?前(?:面|一个|一|1)(?:个)?(?:天|日|晚|{_WEEK}|周期)|前面?(?:\d+|[两二三四五六七八九十]+)天|上一(?:个)?周期|之前的一周|更早的那一周")
_COMPARE = re.compile(r"对比|比较(?!好|合适|适合)|对照|相[比差]|比起|比一下|一比|比(?:前|上|这|本|昨|今|\d)|"
                      r"(?:跟|(?<!总)和|同|与).{1,14}(?:比|差|放一|相当)|差距|差别|几倍|赶上|做参照|哪.{0,3}更|谁的|"
                      r"比工作日|超过前|有没有变[长短]|再前面")


def _number(text: str) -> int:
    # Colloquial magnitudes such as 一万二 are ambiguous for a write.
    if re.search(r"[百千万][一二两三四五六七八九]$", text):
        return 0
    if text.isdigit():
        return int(text) if len(text) <= 18 else 0
    digits = dict(zip("零一二三四五六七八九", range(10))) | {"两": 2}
    total = current = 0
    previous = 100000000
    for ch in text:
        if ch in digits:
            if current:
                return 0
            current = digits[ch]
        else:
            scale = {"十": 10, "百": 100, "千": 1000, "万": 10000}.get(ch)
            if not scale or scale >= previous and scale != 10000:
                return 0
            if not current and not (scale == 10 and not total or scale == 10000 and total):
                return 0
            if scale == 10000:
                if total >= 10000:
                    return 0
                total = (total + current) * scale
            else:
                total += (current or 1) * scale
            previous, current = scale, 0
    return total + current


def _length(count: str, unit: str) -> int:
    days = _number(count) * (7 if re.fullmatch(_WEEK, unit) else 1)
    if not 1 <= days <= 90:
        raise ValueError("请指定 1 到 90 天的时间范围。")
    return days


def _span(start: date, end: date) -> Window:
    window = Window(start, end)
    if not 1 <= window.days <= 366:
        raise ValueError("请按先后顺序给出 1 至 366 天的查询范围。")
    return window


def _calendar(token: str, today: date) -> Window:
    if re.fullmatch(_DATE, token):
        parts = list(map(int, re.findall(r"\d+", token)))
        try:
            day = date(*parts) if len(parts) == 3 else date(today.year, *parts)
        except ValueError as error:
            raise ValueError("请检查日期是否有效。") from error
        return Window(day, day)
    if token.endswith("月"):
        end = today.replace(day=1) - timedelta(days=1) if token.startswith("上") else today
        return Window(end.replace(day=1), end)
    if re.search(_WEEK, token):
        offset = 2 if token.startswith("上上") else int(token.startswith("上"))
        monday = today - timedelta(days=today.weekday() + 7 * offset)
        if token.endswith("末"):
            return Window(monday + timedelta(days=5), monday + timedelta(days=6))
        if token[-1] in "一二三四五六日天":
            day = monday + timedelta(days="一二三四五六日".index(token[-1].replace("天", "日")))
            return Window(day, day)
        return Window(monday, monday + timedelta(days=6) if offset else today)
    day = today + timedelta(days={"前": -2, "昨": -1, "今": 0, "明": 1, "后": 2}[token[0]])
    return Window(day, day)


def prior_window(previous: dict | None) -> Window | None:
    if previous and previous.get("start") and previous.get("end"):
        return _span(date.fromisoformat(previous["start"]), date.fromisoformat(previous["end"]))
    return None


def _windows(text: str, today: date, previous: dict | None = None) -> tuple[Window, ...]:
    """Resolve explicit periods before interpreting anaphora such as 前一天."""
    windows = []
    last = 0
    compare = bool(_COMPARE.search(text))
    try:
        for match in _WINDOW.finditer(text):
            if match.start() < last:
                continue
            between = text[last:match.start()].strip()
            last = match.end()
            if match[1]:
                days = _length(*match.groups())
                window = Window(today - timedelta(days=days - 1), today)
                if days == 14 and compare and re.fullmatch(_WEEK, match[2]) and not _PREVIOUS.search(text):
                    windows.append(Window(window.start, today - timedelta(days=7)))
                    window = Window(today - timedelta(days=6), today)
            else:
                window = _calendar(match[0], today)
                if window.days == 1 and (length := _FROM.match(text, last)):
                    days = _length(*length.groups())
                    window = Window(window.start, window.start + timedelta(days=days - 1))
                    last = length.end()
                # In 上周二到周五 and 12月3日至9日 the end inherits the omitted scope.
                if re.search(_WEEK, match[0]) and window.days == 1 and (
                        end := re.match(rf"\s*(?:至|到)\s*{_WEEK}([一二三四五六日天])", text[last:])):
                    offset = "一二三四五六日".index(end[1].replace("天", "日")) - window.start.weekday()
                    window = _span(window.start, window.start + timedelta(days=offset))
                    last += end.end()
                elif re.fullmatch(_DATE, match[0]) and (end := re.match(
                        r"\s*(?:至|到)\s*(\d{1,2})[日号]", text[last:])):
                    try:
                        end_day = window.start.replace(day=int(end[1]))
                    except ValueError as error:
                        raise ValueError("请检查日期是否有效。") from error
                    window = _span(window.start, end_day)
                    last += end.end()
            if windows and between in {"至", "到", "~", "～", "—", "-"}:
                window = _span(windows.pop().start, window.end)
            windows.append(window)
        reference = prior_window(previous)
        if len(windows) == 1 and "周末" in text and "工作日" in text:
            saturday = windows[0].start
            windows.append(Window(saturday - timedelta(days=5), saturday - timedelta(days=1)))
        relative = _PREVIOUS.search(text)
        if relative and len(windows) < 2:
            anchor = windows[0] if windows else reference
            if not anchor and re.fullmatch(r"前(?:\d+|[两二三四五六七八九十]+)天", relative[0]):
                anchor = Window(today, today)
            if anchor:
                unit = relative[0]
                days = 7 if re.search(_WEEK, unit) else 1 if unit.endswith(("日", "天", "晚")) else anchor.days
                if length := re.search(_LENGTH, unit):
                    days = _length(*length.groups())
                windows.append(Window(anchor.start - timedelta(days=days), anchor.start - timedelta(days=1)))
        if compare and len(windows) == 1 and reference and reference != windows[0]:
            windows.append(reference)
    except OverflowError as error:
        raise ValueError("请检查日期是否有效。") from error
    return tuple(sorted(set(windows), key=lambda w: (w.start, w.end)))


def _window(text: str, as_of: date, previous: dict | None) -> Window | None:
    windows = _windows(text, as_of, previous)
    if len(windows) > 1:
        raise ValueError("可以先查一个日期范围。")
    if windows:
        return windows[0]
    if previous and (re.search(r"那|呢|再看|也看|不动|不变|^深睡$|^步数$|^睡眠$", text) or not previous.get("metric")):
        return prior_window(previous)
    return None
