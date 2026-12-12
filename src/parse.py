import json
import re
import uuid
from pathlib import Path

from src.clean import clean_text
from src.contact import extract_contact_info
from src.education import extract_education, highest_education
from src.experience import extract_experience, extract_stated_experience
from src.extract import extract_text
from src.inference import infer_skills
from src.sections import split_sections
from src.skills import extract_skills, extract_skills_with_category


def _bullets(section_text):
    """Turn a section into a list of lines without the bullet symbol."""
    items = [re.sub(r"^[-*]\s*", "", l).strip() for l in section_text.split("\n")]
    return [i for i in items if i]


def parse_text(text, source_name="resume", today=None):
    """Parse already extracted resume text into a dictionary."""
    text = clean_text(text)
    sections = split_sections(text)

    # Education: prefer the Education section, else search the whole text with safe patterns only
    if "education" in sections:
        education = extract_education(sections["education"], in_education_section=True)
    else:
        education = extract_education(text, in_education_section=False)

    # Experience: only from the Experience section (the Education section also has year ranges)
    jobs, years_from_dates = extract_experience(sections.get("experience", ""), today=today)
    stated = extract_stated_experience(text)
    years = years_from_dates if years_from_dates > 0 else (stated or 0.0)

    skills = extract_skills(text)
    projects = _bullets(sections.get("projects", ""))

    return {
        "candidate_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, source_name)),
        "source_file": source_name,
        "contact": extract_contact_info(text),
        "summary": sections.get("summary"),
        "sections_found": [s for s in sections if s != "header"],
        "education": education,
        "highest_education": highest_education(education),
        "experience": jobs,
        "experience_years": years,
        "experience_years_stated": stated,
        "skills": skills,
        "inferred_skills": infer_skills(skills),
        "skills_by_category": extract_skills_with_category(text),
        "projects": projects,
        "raw_text": text,
    }


def parse_resume(file_path, today=None):
    """Full pipeline for one file: extract text -> clean -> parse."""
    file_path = Path(file_path)
    return parse_text(extract_text(file_path), source_name=file_path.name, today=today)


def save_json(data, out_dir="data/parsed"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(data["source_file"]).stem + ".json"
    (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")