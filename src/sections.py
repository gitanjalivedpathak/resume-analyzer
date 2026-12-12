import re

SECTION_HEADERS = {
    "summary": ["summary", "profile", "objective", "career objective", "professional summary",
                "about me", "about", "profile summary"],
    "skills": ["skills", "technical skills", "key skills", "core competencies", "skills summary",
               "skills and tools", "technical proficiency", "technologies"],
    "education": ["education", "academic background", "academic qualifications", "qualifications",
                  "education and qualifications", "academics", "educational qualifications"],
    "experience": ["experience", "work experience", "professional experience", "work history",
                   "employment history", "internships", "internship experience", "employment",
                   "career history"],
    "projects": ["projects", "academic projects", "personal projects", "key projects",
                 "project experience", "notable projects"],
    "certifications": ["certifications", "certificates", "courses", "licenses and certifications",
                       "certifications and courses", "training"],
    "achievements": ["achievements", "awards", "honors", "accomplishments", "awards and achievements"],
}

# Reverse lookup: "work experience" -> "experience"
_HEADER_LOOKUP = {h: sec for sec, names in SECTION_HEADERS.items() for h in names}


def _header_name(line):
    """Return the section name if this line is a section heading, else None."""
    line = line.strip()
    if not line or len(line) > 40:
        return None
    norm = line.lower().replace("&", "and")
    norm = re.sub(r"[^a-z ]", "", norm).strip()     # drop ':' '-' digits etc.
    norm = re.sub(r"\s+", " ", norm)
    return _HEADER_LOOKUP.get(norm)


def split_sections(text):
    """Split cleaned resume text into {section_name: text}.

    Text before the first heading goes into 'header' (name, contact details).
    If a heading appears twice, the content is joined.
    """
    sections = {"header": []}
    current = "header"
    for line in text.split("\n"):
        name = _header_name(line)
        if name:
            current = name
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}