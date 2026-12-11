from pathlib import Path

from src.extract import extract_text

RESUME_DIR = Path("data/resumes")
OUTPUT_DIR = Path("data/extracted_text")
OUTPUT_DIR.mkdir(exist_ok=True)

files = sorted(f for f in RESUME_DIR.iterdir() if f.suffix.lower() in {".pdf", ".docx"})
print(f"Testing {len(files)} resumes\n")

good, empty = 0, []

for f in files:
    text = extract_text(f)
    n_chars = len(text.strip())

    if n_chars < 100:
        status = "EMPTY/TOO SHORT"
        empty.append(f.name)
    else:
        status = "OK"
        good += 1

    print(f"[{status:<15}] {f.name:<40} {n_chars:>6} characters")
    (OUTPUT_DIR / f"{f.stem}.txt").write_text(text, encoding="utf-8")

print(f"\nSuccessful: {good}/{len(files)}")
if empty:
    print("Problem files (probably scanned images):")
    for name in empty:
        print("  -", name)

if files:
    first_text = extract_text(files[0])
    print("\n--- Preview of first resume (first 600 characters) ---")
    print(first_text[:600])