from pathlib import Path

import pandas as pd

from src.extract import extract_text
from src.jd import parse_jd
from src.match import embeddings_available
from src.parse import parse_resume
from src.score import explain, score_candidates

resumes = [parse_resume(f) for f in sorted(Path("data/resumes").iterdir())
           if f.suffix.lower() in {".pdf", ".docx"}]
method = "embedding" if embeddings_available() else "tfidf"
print(f"Similarity method used: {method}\n")

all_rows = []
for jd_file in sorted(Path("data/job_descriptions").glob("*.txt")):
    jd_text = extract_text(jd_file)
    jd = parse_jd(jd_text)
    print("=" * 90)
    print(f"JOB: {jd['title']}   (file: {jd_file.name})")
    print(f"  required skills : {', '.join(jd['required_skills'])}")
    print(f"  preferred skills: {', '.join(jd['preferred_skills']) or '-'}")
    print(f"  min experience  : {jd['min_years']} years   min education: {jd['min_education']}")
    print("-" * 90)

    results = score_candidates(resumes, jd_text, method=method)
    table = pd.DataFrame([{
        "rank": i + 1, "candidate": r["name"], "FIT": r["fit_score"],
        "skills": r["breakdown"]["skills"], "exp": r["breakdown"]["experience"],
        "edu": r["breakdown"]["education"], "semantic": r["breakdown"]["semantic"],
    } for i, r in enumerate(results)])
    print(table.to_string(index=False))

    best = results[0]
    print(f"\n  Best: {best['name']}")
    print("   matched :", ", ".join(best["matched_skills"] + [s + " (inferred)" for s in best["matched_inferred"]]))
    print("   missing :", ", ".join(best["missing_required"]) or "-")
    print("   why     :", explain(best))
    print()
    for r in results:
        all_rows.append({"job": jd_file.stem, "candidate": r["name"], "fit_score": r["fit_score"], **r["breakdown"]})

Path("data").mkdir(exist_ok=True)
pd.DataFrame(all_rows).to_csv("data/fit_scores.csv", index=False)
print("Saved all scores to data/fit_scores.csv")