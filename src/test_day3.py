from pathlib import Path

import pandas as pd

from src.clean import clean_text
from src.contact import extract_contact_info
from src.extract import extract_text

RESUME_DIR = Path("data/resumes")
files = sorted(f for f in RESUME_DIR.iterdir() if f.suffix.lower() in {".pdf", ".docx"})

rows = []
for f in files:
    cleaned = clean_text(extract_text(f))
    info = extract_contact_info(cleaned)
    info["file"] = f.name
    rows.append(info)

df = pd.DataFrame(rows)[["file", "name", "email", "phone", "linkedin", "github"]]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 40)
print(df.to_string(index=False))

print("\nFound per field (out of", len(df), "resumes):")
for col in ["name", "email", "phone", "linkedin", "github"]:
    print(f"  {col:<9} {df[col].notna().sum()}/{len(df)}")

df.to_csv("data/contact_output.csv", index=False)
print("\nSaved to data/contact_output.csv")