import re

_L = r"(?<![A-Za-z])"
_R = r"(?![A-Za-z])"

# Abbreviations that are safe anywhere in the text
_SAFE_ABBR = (r"B\.?\s?Tech\.?|M\.?\s?Tech\.?|B\.\s?E\.|M\.\s?E\.|B\.?\s?Sc\.?|M\.?\s?Sc\.?|"
              r"BCA|MCA|BBA|MBA|B\.?\s?Com\.?|M\.?\s?Com\.?|Ph\.?\s?D\.?|B\.?\s?Arch|B\.?\s?Des|M\.?\s?Des")
# Ambiguous ('MS' can mean Microsoft, 'BE' is a normal word): only used inside the Education section
_RISKY_ABBR = r"BE|ME|BS|MS|BA|MA|B\.S\.|M\.S\.|B\.A\.|M\.A\."
_LONG = (r"Bachelor(?:'s|s)?(?:\s+of\s+[A-Za-z]+)?|Master(?:'s|s)?(?:\s+of\s+[A-Za-z]+)?|"
         r"Doctor of Philosophy|Doctorate|Diploma|Associate Degree")

SAFE_RE = re.compile(_L + "(" + _SAFE_ABBR + ")" + _R)               # case-sensitive on purpose
RISKY_RE = re.compile(_L + "(" + _SAFE_ABBR + "|" + _RISKY_ABBR + ")" + _R)
LONG_RE = re.compile(_L + "(" + _LONG + ")" + _R, re.I)

FIELD_RE = re.compile(r"^\s*(?:in|of)\s+([A-Za-z&/ ]+?)(?=\s*[,(|\-\n]|\s+\d|$)")
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
GPA_RE = re.compile(r"(?:(?:CGPA|GPA)\s*[:\-]?\s*(\d{1,2}(?:\.\d{1,2})?))|(?:(\d{1,2}(?:\.\d{1,2})?)\s*(?:/\s*(?:10|4)(?:\.0)?)?\s*(?:CGPA|GPA))", re.I)
INSTITUTION_RE = re.compile(
    r"((?:[A-Z][A-Za-z.&'\-]*\s+){0,5}(?:University|Institute|College|Academy|Vidyapeeth|School)"
    r"(?:\s+of\s+(?:[A-Z][A-Za-z&]*\s*){1,4})?)")
INSTITUTION_ABBR_RE = re.compile(r"\b((?:IIT|NIT|IIIT|BITS|JNTUH?|VIT|SRM|MIT)(?:\s+[A-Z][a-z]+)?)")

LEVEL_RANK = {"Diploma": 1, "Bachelor": 2, "Master": 3, "PhD": 4}


def degree_level(token):
    t = re.sub(r"[^a-z]", "", token.lower())
    if t.startswith(("bachelor", "associate")) or t in {"btech", "be", "bsc", "bca", "bba", "bcom", "bs", "ba", "barch", "bdes"}:
        return "Bachelor"
    if t.startswith(("master",)) or t in {"mtech", "me", "msc", "mca", "mba", "mcom", "ms", "ma", "mdes"}:
        return "Master"
    if t.startswith(("doctor", "phd")):
        return "PhD"
    if t.startswith("diploma"):
        return "Diploma"
    return None


def _first_degree(line, risky):
    """Find the earliest degree mention in a line. Returns the regex match or None."""
    candidates = []
    for rx in (RISKY_RE if risky else SAFE_RE, LONG_RE):
        m = rx.search(line)
        if m:
            candidates.append(m)
    return min(candidates, key=lambda m: m.start()) if candidates else None


def extract_education(text, in_education_section=True):
    """Return a list of dicts: degree, level, field, institution, year, gpa."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    entries = []
    i = 0
    while i < len(lines):
        m = _first_degree(lines[i], risky=in_education_section)
        if not m:
            i += 1
            continue
        # The details (university, year, GPA) can be on the same line or the next three
        context_lines = [lines[i]]
        for nxt in lines[i + 1:i + 4]:
            if _first_degree(nxt, risky=in_education_section):
                break
            context_lines.append(nxt)
        context = " ; ".join(context_lines)   # ";" stops names running across lines

        token = m.group(1).strip()
        fm = FIELD_RE.match(lines[i][m.end():])
        field = fm.group(1).strip() if fm else None
        if field and len(field.split()) > 6:
            field = " ".join(field.split()[:6])

        inst = INSTITUTION_RE.search(context) or INSTITUTION_ABBR_RE.search(context)
        years = YEAR_RE.findall(context)
        gm = GPA_RE.search(context)

        entries.append({
            "degree": token.rstrip("."),
            "level": degree_level(token),
            "field": field,
            "institution": inst.group(1).strip() if inst else None,
            "year": int(years[-1]) if years else None,
            "gpa": float(gm.group(1) or gm.group(2)) if gm else None,
        })
        i += len(context_lines)
    return entries


def highest_education(entries):
    levels = [e["level"] for e in entries if e.get("level")]
    return max(levels, key=lambda l: LEVEL_RANK[l]) if levels else None