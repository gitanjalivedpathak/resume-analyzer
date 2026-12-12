import json
from pathlib import Path

import pandas as pd

from src.parse import parse_resume, save_json

files = sorted(f for f in Path("data/resumes").iterdir() if f.suffix.lower() in {".pdf", ".docx"})

rows = []
for f in files:
    data = parse_resume(f)
    save_json(data)
    edu = data["education"][0] if data["education"] else {}
    rows.append({
        "file": f.name[:28],
        "name": data["contact"]["name"],
        "education": data["highest_education"],
        "field": edu.get("field"),
        "exp_years": data["experience_years"],
        "skills": len(data["skills"]),
        "inferred": len(data["inferred_skills"]),
        "sections": len(data["sections_found"]),
    })

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print(pd.DataFrame(rows).to_string(index=False))
print("\nJSON files saved in data/parsed/")

# Show one full example (without the long raw text)
example = parse_resume(files[0])
example.pop("raw_text")
print("\n--- Example JSON:", files[0].name, "---")
print(json.dumps(example, indent=2))