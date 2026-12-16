from pathlib import Path

import numpy as np
import pandas as pd

from src.extract import extract_text
from src.match import embedding_similarity, embeddings_available, profile_text, tfidf_similarity
from src.parse import parse_resume
from src.score import score_candidates

RESUME_DIR, JD_DIR = Path("data/resumes"), Path("data/job_descriptions")
K = 3


# ---------------------------------------------------------------- metrics
def precision_at_k(rels, k):
    """Of the top k, what share are real fits (relevance >= 1)?"""
    return sum(r >= 1 for r in rels[:k]) / k


def mrr(rels):
    """1 / position of the first real fit. 1.0 = best candidate is a real fit."""
    for i, r in enumerate(rels, 1):
        if r >= 1:
            return 1 / i
    return 0.0


def ndcg_at_k(rels, k):
    """Rewards putting strong fits (2) above partial fits (1) and early positions. 1.0 = perfect."""
    def dcg(xs):
        return sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(xs[:k]))
    ideal = dcg(sorted(rels, reverse=True))
    return dcg(rels) / ideal if ideal else 0.0


# ---------------------------------------------------------------- rankings
def load_candidates():
    parsed = []
    for f in sorted(RESUME_DIR.iterdir()):
        if f.suffix.lower() in {".pdf", ".docx"}:
            p = parse_resume(f)
            if p["raw_text"].strip():              # skip scanned files, like the app does
                parsed.append(p)
    return parsed


def rankings_for_job(parsed, jd_text, use_embeddings):
    """Return {method: [file names from best to worst]}."""
    out = {}
    s = tfidf_similarity([p["raw_text"] for p in parsed], jd_text)
    out["keyword_only"] = [parsed[i]["source_file"] for i in np.argsort(s)[::-1]]
    out["fit_score_tfidf"] = [r["file"] for r in score_candidates(parsed, jd_text, method="tfidf")]
    if use_embeddings:
        s = embedding_similarity([profile_text(p) for p in parsed], jd_text)
        out["semantic_only"] = [parsed[i]["source_file"] for i in np.argsort(s)[::-1]]
        out["fit_score_embed"] = [r["file"] for r in score_candidates(parsed, jd_text, method="embedding")]
    return out


def evaluate():
    labels = pd.read_csv("data/ranking_labels.csv")
    lookup = {(r.job, r.file): int(r.relevance) for r in labels.itertuples()}
    parsed = load_candidates()
    use_emb = embeddings_available()
    if not use_emb:
        print("[INFO] Embedding model not available here -> only keyword-based methods are evaluated.\n")

    rows, top_rows = [], []
    for jd_file in sorted(JD_DIR.glob("*.txt")):
        job = jd_file.stem
        for method, ranked in rankings_for_job(parsed, extract_text(jd_file), use_emb).items():
            rels = [lookup.get((job, f), 0) for f in ranked]
            rows.append({"job": job, "method": method, f"P@{K}": precision_at_k(rels, K),
                         "MRR": mrr(rels), f"nDCG@{K}": ndcg_at_k(rels, K)})
            top_rows.append({"job": job, "method": method,
                             "top3": " > ".join(f.split("_")[0].title() for f in ranked[:3]),
                             "top1_is_strong_fit": rels[0] == 2})
    return pd.DataFrame(rows), pd.DataFrame(top_rows)


if __name__ == "__main__":
    per_job, tops = evaluate()
    pd.set_option("display.width", 200)
    summary = per_job.drop(columns="job").groupby("method").mean().round(3)
    summary["top1_strong_%"] = (tops.groupby("method")["top1_is_strong_fit"].mean() * 100).round(0)
    print("=== Average over all jobs (higher is better, max 1.0) ===")
    print(summary.sort_values(f"nDCG@{K}", ascending=False).to_string())

    print(f"\n=== nDCG@{K} per job ===")
    print(per_job.pivot(index="job", columns="method", values=f"nDCG@{K}").round(2).to_string())

    print("\n=== Top 3 chosen by each method ===")
    print(tops.drop(columns="top1_is_strong_fit").to_string(index=False))

    Path("reports").mkdir(exist_ok=True)
    summary.to_csv("reports/ranking_results.csv")
    per_job.to_csv("reports/ranking_per_job.csv", index=False)
    print("\nSaved reports/ranking_results.csv and reports/ranking_per_job.csv")