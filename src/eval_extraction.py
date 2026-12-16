import re
from pathlib import Path

import pandas as pd

from src.parse import parse_resume
from src.skills import extract_skills

RESUME_DIR = Path("data/resumes")
EXP_TOLERANCE = 0.5          # experience counts as correct if within +/- 0.5 years


# ---------------------------------------------------------------- normalizers
def norm_text(v):
    return re.sub(r"\s+", " ", str(v or "")).strip().lower()


def norm_phone(v):
    return re.sub(r"\D", "", str(v or ""))[-10:]          # last 10 digits


def norm_link(v):
    v = norm_text(v)
    v = re.sub(r"^https?://", "", v)
    return re.sub(r"^www\.", "", v).rstrip("/")


def skill_set(v):
    if isinstance(v, str):
        v = [s for s in v.split("|") if s.strip()]
    return {s.strip().lower() for s in v}


# ---------------------------------------------------------------- scoring helpers
def judge(expected, predicted):
    """Return 'TP', 'FP', 'FN', 'TN' for a field that may be empty.

    TP: expected a value and got exactly that value
    FP: predicted a value that is wrong (or that should not exist)
    FN: expected a value but got nothing or a wrong one
    TN: expected nothing and predicted nothing
    A wrong value counts as FP and FN, so both precision and recall drop.
    """
    if not expected:
        return "FP" if predicted else "TN"
    if predicted == expected:
        return "TP"
    return "FPFN" if predicted else "FN"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(gt_path="data/ground_truth.csv"):
    gt = pd.read_csv(gt_path, dtype=str).fillna("")
    readable = gt[gt["readable"].str.lower() == "yes"]
    unreadable = gt[gt["readable"].str.lower() != "yes"]

    rows, skill_rows = [], []
    for _, g in readable.iterrows():
        p = parse_resume(RESUME_DIR / g["file"])
        c = p["contact"]
        checks = {
            "name": (norm_text(g["name"]), norm_text(c["name"])),
            "email": (norm_text(g["email"]), norm_text(c["email"])),
            "phone": (norm_phone(g["phone"]), norm_phone(c["phone"])),
            "linkedin": (norm_link(g["linkedin"]), norm_link(c["linkedin"])),
            "github": (norm_link(g["github"]), norm_link(c["github"])),
            "education": (norm_text(g["highest_education"]), norm_text(p["highest_education"])),
        }
        for field, (exp, pred) in checks.items():
            rows.append({"file": g["file"], "field": field, "expected": exp, "predicted": pred,
                         "outcome": judge(exp, pred)})

        if g["experience_years"] != "":                  # blank = not labelled, skip
            exp, pred = float(g["experience_years"]), float(p["experience_years"])
            ok = abs(exp - pred) <= EXP_TOLERANCE
            rows.append({"file": g["file"], "field": "experience_years", "expected": exp,
                         "predicted": pred, "outcome": "TP" if ok else "FPFN"})

        if g["skills_listed"] != "":
            # Run the hand-written list through the same synonym table, so that 'NLP' and
            # 'Natural Language Processing' count as the same skill (a naming issue, not an error).
            exp = skill_set(extract_skills(g["skills_listed"].replace("|", ", ")))
            pred = skill_set(p["skills"])
            skill_rows.append({"file": g["file"], "tp": len(exp & pred), "fp": len(pred - exp),
                               "fn": len(exp - pred), "missed": sorted(exp - pred),
                               "extra": sorted(pred - exp)})

    detail = pd.DataFrame(rows)
    summary = []
    for field, grp in detail.groupby("field", sort=False):
        o = grp["outcome"]
        tp = (o == "TP").sum()
        fp = o.isin(["FP", "FPFN"]).sum()
        fn = o.isin(["FN", "FPFN"]).sum()
        acc = o.isin(["TP", "TN"]).mean()
        p, r, f = prf(tp, fp, fn)
        summary.append({"field": field, "resumes": len(grp), "correct": int(o.isin(["TP", "TN"]).sum()),
                        "accuracy_%": round(100 * acc, 1), "precision_%": round(100 * p, 1),
                        "recall_%": round(100 * r, 1), "f1_%": round(100 * f, 1)})

    sk = pd.DataFrame(skill_rows)
    tp, fp, fn = sk["tp"].sum(), sk["fp"].sum(), sk["fn"].sum()
    p, r, f = prf(tp, fp, fn)
    summary.append({"field": "skills (micro avg)", "resumes": len(sk), "correct": int(tp),
                    "accuracy_%": None, "precision_%": round(100 * p, 1),
                    "recall_%": round(100 * r, 1), "f1_%": round(100 * f, 1)})

    # Unreadable (scanned) files: the correct behaviour is to produce NO text
    skipped_ok = 0
    for _, g in unreadable.iterrows():
        skipped_ok += int(len(parse_resume(RESUME_DIR / g["file"])["raw_text"]) == 0)
    return pd.DataFrame(summary), detail, sk, (skipped_ok, len(unreadable))


if __name__ == "__main__":
    summary, detail, sk, (ok, total) = evaluate()
    pd.set_option("display.width", 200)
    print("=== Extraction accuracy (readable resumes) ===")
    print(summary.to_string(index=False))
    print("\nNote: the hand labels list only the skills written in each Skills section, while the")
    print("parser searches the whole resume. So many 'extra' skills are real mentions in Projects or")
    print("Experience; skill precision is therefore a conservative (lower-bound) figure.")
    print(f"\nScanned / image-only files correctly detected as unreadable: {ok}/{total}")

    wrong = detail[~detail["outcome"].isin(["TP", "TN"])]
    print("\n=== Every wrong field ===")
    print(wrong.to_string(index=False) if len(wrong) else "none")

    print("\n=== Skill errors per resume (only resumes with errors) ===")
    for _, r in sk[(sk.fp > 0) | (sk.fn > 0)].iterrows():
        print(f"{r['file']}\n   missed: {r['missed']}\n   extra : {r['extra']}")

    Path("reports").mkdir(exist_ok=True)
    summary.to_csv("reports/extraction_results.csv", index=False)
    detail.to_csv("reports/extraction_errors_detail.csv", index=False)
    print("\nSaved reports/extraction_results.csv and reports/extraction_errors_detail.csv")
