from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.extract import extract_text
from src.match import embeddings_available, embedding_similarity, profile_text, tfidf_similarity
from src.parse import parse_resume

resumes = [parse_resume(f) for f in sorted(Path("data/resumes").iterdir())
           if f.suffix.lower() in {".pdf", ".docx"}]
jds = {f.stem: extract_text(f) for f in sorted(Path("data/job_descriptions").glob("*.txt"))}
names = [r["contact"]["name"] or r["source_file"] for r in resumes]

use_embeddings = embeddings_available()


def build_table(score_fn):
    table = pd.DataFrame(index=names)
    for jd_name, jd_text in jds.items():
        table[jd_name] = score_fn(jd_text)
    return table


tfidf_table = build_table(lambda jd: tfidf_similarity([r["raw_text"] for r in resumes], jd))
tables = {"TF-IDF": tfidf_table}
if use_embeddings:
    tables["Embeddings"] = build_table(lambda jd: embedding_similarity([profile_text(r) for r in resumes], jd))

pd.set_option("display.width", 250)
for method, table in tables.items():
    print("\n" + "=" * 80)
    print(f"{method}: similarity of each resume (rows) with each job description (columns)")
    print("=" * 80)
    print((table * 100).round(1).to_string())
    print(f"\nTop 3 candidates per job ({method}):")
    for jd_name in table.columns:
        top = table[jd_name].sort_values(ascending=False).head(3)
        print(f"  {jd_name:<18}", ", ".join(f"{n} ({s*100:.0f}%)" for n, s in top.items()))

# ---- heatmap for the report
Path("reports").mkdir(exist_ok=True)
fig, axes = plt.subplots(1, len(tables), figsize=(7 * len(tables), 5), squeeze=False)
for ax, (method, table) in zip(axes[0], tables.items()):
    im = ax.imshow(table.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)
    ax.set_title(f"{method} similarity")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.values[i, j]*100:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.savefig("reports/similarity_heatmap.png", dpi=150)
print("\nHeatmap saved to reports/similarity_heatmap.png")