import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/(?:in|pub)/[A-Za-z0-9\-_%]+/?", re.I)
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9\-_]+/?", re.I)
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w])([+(]{0,2}\d[\d\s\-().]{8,17}\d)(?![\w])")


def extract_email(text):
    m = EMAIL_RE.search(text)
    return m.group(0) if m else None


def extract_linkedin(text):
    m = LINKEDIN_RE.search(text)
    return m.group(0).rstrip("/") if m else None


def extract_github(text):
    m = GITHUB_RE.search(text)
    return m.group(0).rstrip("/") if m else None


def extract_phone(text):
    """Find the first thing that looks like a phone number (10-13 digits).

    Skips date ranges such as '2021 - 2023'.
    """
    for m in PHONE_CANDIDATE_RE.finditer(text):
        candidate = m.group(1).strip()
        digits = re.sub(r"\D", "", candidate)
        if not 10 <= len(digits) <= 13:
            continue
        if len(re.findall(r"\b(?:19|20)\d{2}\b", candidate)) >= 2:  # looks like years
            continue
        return candidate
    return None


def extract_name(text):
    """Guess the name: the first short line with only letters, no digits or @.

    Simple heuristic that works for most resumes. Weak spots: resumes that start
    with a title like 'RESUME' or 'Curriculum Vitae' (we skip those words).
    """
    skip = {"resume", "curriculum vitae", "cv", "profile", "summary", "contact"}
    for line in text.split("\n")[:8]:
        line = line.strip()
        if not line or line.lower() in skip:
            continue
        if any(ch.isdigit() for ch in line) or "@" in line:
            continue
        words = line.replace(".", " ").split()
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z'\-]+", w) for w in words):
            return line.title() if line.isupper() else line
    return None


def extract_contact_info(text):
    """Run all extractors and return one dictionary."""
    return {
        "name": extract_name(text),
        "email": extract_email(text),
        "phone": extract_phone(text),
        "linkedin": extract_linkedin(text),
        "github": extract_github(text),
    }