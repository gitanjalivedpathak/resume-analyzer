import re
from pathlib import Path

import pandas as pd

SKILLS_PATH = Path("data/skills.csv")

# A skill must not be glued to other letters/digits/+/#.
# This stops "sql" matching inside "mysql" and "java" matching inside "javascript".
_LEFT = r"(?<![A-Za-z0-9+#])"
_RIGHT = r"(?![A-Za-z0-9+#])"


def load_skills(path=SKILLS_PATH):
    """Read skills.csv -> DataFrame with columns: skill, category, synonyms."""
    df = pd.read_csv(path).fillna("")
    return df


def build_matchers(df):
    """For every skill, build one regex that matches its name or any synonym.

    Returns a list of (skill_name, category, compiled_regex).
    """
    matchers = []
    for _, row in df.iterrows():
        names = [row["skill"]] + [s for s in str(row["synonyms"]).split("|") if s.strip()]
        names = sorted({n.strip().lower() for n in names}, key=len, reverse=True)
        pattern = _LEFT + "(?:" + "|".join(re.escape(n) for n in names) + ")" + _RIGHT
        matchers.append((row["skill"], row["category"], re.compile(pattern, re.I)))
    return matchers


_MATCHERS = None


def _get_matchers():
    global _MATCHERS
    if _MATCHERS is None:
        _MATCHERS = build_matchers(load_skills())
    return _MATCHERS


def _remove_links(text):
    """Remove emails and profile links, so 'github.com/rahul' is not counted as the GitHub skill."""
    text = re.sub(r"\S+@\S+", " ", text)
    # a label followed by its link:  'GitHub: https://github.com/rahul'  -> removed completely
    text = re.sub(r"\b(?:github|gitlab|linkedin)\s*[:\-]\s*(?:https?://)?(?:www\.)?(?:github|linkedin|gitlab)\.com/\S*",
                  " ", text, flags=re.I)
    text = re.sub(r"(?:https?://)?(?:www\.)?(?:github|linkedin|gitlab)\.com/\S*", " ", text, flags=re.I)
    return text.replace("\n", " ")


def extract_skills(text):
    """Return a sorted list of canonical skill names found in the text."""
    text = _remove_links(text)
    found = [skill for skill, _, rx in _get_matchers() if rx.search(text)]
    return sorted(found)


def extract_skills_with_category(text):
    """Return {category: [skills]} for nicer display and charts."""
    text = _remove_links(text)
    grouped = {}
    for skill, cat, rx in _get_matchers():
        if rx.search(text):
            grouped.setdefault(cat, []).append(skill)
    return {c: sorted(v) for c, v in sorted(grouped.items())}