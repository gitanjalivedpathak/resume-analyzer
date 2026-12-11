from pathlib import Path

DATA_DIR = Path("data")
resume_dir = DATA_DIR / "resumes"
jd_dir = DATA_DIR / "job_descriptions"

resumes = [f for f in resume_dir.iterdir() if f.suffix.lower() in {".pdf", ".docx"}]
jds = [f for f in jd_dir.iterdir() if f.suffix.lower() == ".txt"]

print(f"Resumes found: {len(resumes)}")
for r in resumes:
    print(f"  - {r.name} ({r.stat().st_size / 1024:.1f} KB)")

print(f"\nJob descriptions found: {len(jds)}")
for j in jds:
    print(f"  - {j.name}")

if len(resumes) < 10:
    print("\nTip: collect at least 15 resumes for a meaningful evaluation.")
if len(jds) < 3:
    print("Tip: collect at least 3-5 job descriptions.")