import re

from src.clean import clean_text
from src.education import LEVEL_RANK, LONG_RE, SAFE_RE, degree_level
from src.skills import extract_skills

# Lines containing these words describe 'nice to have' skills
PREFERRED_RE = re.compile(r"\b(plus|preferred|nice to have|bonus|desirable|good to have|advantage)\b", re.I)

RANGE_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I)
PLUS_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)", re.I)
PLAIN_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", re.I)
TITLE_RE = re.compile(r"job\s*title\s*[:\-]\s*(.+)", re.I)


def parse_required_years(text):
    """Minimum years of experience asked for: '1-3 years' -> 1, '3+ years' -> 3, '0-2 years' -> 0."""
    for line in text.split("\n"):
        if not re.search(r"year|yrs", line, re.I):
            continue
        for rx in (RANGE_YEARS_RE, PLUS_YEARS_RE, PLAIN_YEARS_RE):
            m = rx.search(line)
            if m:
                return float(m.group(1))
    return None


def parse_required_education(text):
    """Lowest degree level mentioned: "Bachelor's or Master's" -> 'Bachelor'. None if not stated."""
    levels = set()
    for rx in (LONG_RE, SAFE_RE):
        for m in rx.finditer(text):
            lvl = degree_level(m.group(1))
            if lvl:
                levels.add(lvl)
    return min(levels, key=lambda l: LEVEL_RANK[l]) if levels else None


def parse_jd(text):
    """Return a dictionary describing what the job asks for."""
    text = clean_text(text)
    required, preferred = set(), set()
    for line in text.split("\n"):
        skills = extract_skills(line)
        if not skills:
            continue
        (preferred if PREFERRED_RE.search(line) else required).update(skills)
    preferred -= required          # a skill listed as required stays required

    m = TITLE_RE.search(text)
    title = m.group(1).strip() if m else (text.split("\n")[0].strip() if text else "")
    return {
        "title": title,
        "required_skills": sorted(required),
        "preferred_skills": sorted(preferred),
        "min_years": parse_required_years(text),
        "min_education": parse_required_education(text),
        "text": text,
    }