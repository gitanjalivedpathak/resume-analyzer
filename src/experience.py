import re
from datetime import date

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

_MONTH_NAME = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"


def _date_pattern(tag):
    # 'Jun 2023'  |  '06/2023'  |  '2023'
    return (rf"(?:(?P<m{tag}>{_MONTH_NAME})[\s,]*(?P<y{tag}>(?:19|20)\d{{2}})"
            rf"|(?P<n{tag}>0?[1-9]|1[0-2])/(?P<z{tag}>(?:19|20)\d{{2}})"
            rf"|(?P<w{tag}>(?:19|20)\d{{2}}))")


_END_WORDS = r"(?P<now>Present|Current|Currently|Now|Till\s+date|To\s+date|Ongoing)"
RANGE_RE = re.compile(
    rf"{_date_pattern('1')}\s*(?:-|to|until|till)\s*(?:{_date_pattern('2')}|{_END_WORDS})", re.I)

STATED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:\w+\s+){0,3}?experience", re.I)


def _read_date(m, tag):
    """Return (year, month, month_was_given)."""
    g = m.groupdict()
    if g.get(f"m{tag}"):
        return int(g[f"y{tag}"]), _MONTHS[g[f"m{tag}"][:3].lower()], True
    if g.get(f"n{tag}"):
        return int(g[f"z{tag}"]), int(g[f"n{tag}"]), True
    return int(g[f"w{tag}"]), 1, False


def parse_range(match, today=None):
    """Convert one regex match to (start_index, end_index, months). Index = year*12 + month."""
    today = today or date.today()
    y1, m1, explicit1 = _read_date(match, "1")
    if match.group("now"):
        y2, m2, explicit2 = today.year, today.month, True
    else:
        y2, m2, explicit2 = _read_date(match, "2")
    start, end = y1 * 12 + m1, y2 * 12 + m2
    if end < start:
        return None
    # 'Jun 2023 - Dec 2023' counts both months (7). '2020 - 2022' counts 24.
    months = end - start + (1 if explicit1 and explicit2 else 0)
    return start, end, max(months, 1)


def extract_experience(text, today=None):
    """Return (jobs, total_years) from the Experience section text.

    jobs: list of dicts with title, company, duration, months.
    total_years: overlapping periods are counted only once.
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    jobs, intervals = [], []
    for idx, line in enumerate(lines):
        if line.startswith("-"):                     # a bullet point, not a job heading
            continue
        m = RANGE_RE.search(line)
        if not m:
            continue
        parsed = parse_range(m, today)
        if not parsed:
            continue
        start, end, months = parsed

        rest = (line[:m.start()] + " " + line[m.end():])
        rest = re.sub(r"[|()\[\]@]", ",", rest)
        if not re.sub(r"[\s,\-]", "", rest) and idx > 0:   # date alone on its line -> use previous line
            rest = lines[idx - 1]
        parts = [p.strip(" -,") for p in re.split(r",|\s+at\s+|\s+-\s+", rest) if p.strip(" -,")]
        jobs.append({
            "title": parts[0] if parts else None,
            "company": parts[1] if len(parts) > 1 else None,
            "duration": m.group(0).strip(),
            "months": months,
        })
        intervals.append((start, end + (1 if months > end - start else 0)))

    # Merge overlapping periods so parallel jobs are not double counted
    total_months = 0
    for start, end in _merge(intervals):
        total_months += max(end - start, 1)
    return jobs, round(total_months / 12, 1)


def _merge(intervals):
    merged = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def extract_stated_experience(text):
    """Find statements like '3 years of experience' anywhere in the resume."""
    values = [float(v) for v in STATED_RE.findall(text)]
    return max(values) if values else None