from pathlib import Path

from src.clean import clean_text
from src.extract import extract_text
from src.skills import extract_skills, load_skills

df = load_skills()
print(f"Skill dictionary: {len(df)} skills in {df['category'].nunique()} categories\n")

print("=" * 70)
print("RESUMES")
print("=" * 70)
for f in sorted(Path("data/resumes").iterdir()):
    if f.suffix.lower() not in {".pdf", ".docx"}:
        continue
    skills = extract_skills(clean_text(extract_text(f)))
    print(f"\n{f.name}  ({len(skills)} skills)")
    print("  ", ", ".join(skills))

print("\n" + "=" * 70)
print("JOB DESCRIPTIONS")
print("=" * 70)
jd_dir = Path("data/job_descriptions")
if jd_dir.exists():
    for f in sorted(jd_dir.glob("*.txt")):
        skills = extract_skills(clean_text(extract_text(f)))
        print(f"\n{f.name}  ({len(skills)} skills)")
        print("  ", ", ".join(skills))