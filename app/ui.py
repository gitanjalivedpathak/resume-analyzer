import json
import os
import sys
import tempfile
from html import escape
from pathlib import Path

# Make 'src' importable and data paths work, however the app is started
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
import streamlit as st

from src.extract import extract_text
from src.jd import parse_jd
from src.parse import parse_text
from src.score import DEFAULT_WEIGHTS, explain, score_candidates

st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")

RESUME_DIR = ROOT / "data" / "resumes"
JD_DIR = ROOT / "data" / "job_descriptions"


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False)
def parse_upload(name: str, data: bytes) -> dict:
    """Parse one resume given its file name and bytes (cached, so reruns are instant)."""
    suffix = Path(name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        text = extract_text(path)
    finally:
        os.unlink(path)                       # the uploaded file is not kept on disk
    return parse_text(text, source_name=name)


def chips(items, kind):
    """Coloured skill tags. kind: 'match' (green), 'inferred' (blue), 'missing' (red)."""
    colors = {"match": "46,160,67", "inferred": "56,139,253", "missing": "248,81,73"}
    rgb = colors[kind]
    if not items:
        return "<span style='opacity:0.6'>none</span>"
    return "".join(
        f"<span style='display:inline-block;padding:2px 10px;margin:2px 6px 2px 0;border-radius:12px;"
        f"border:1px solid rgb({rgb});background:rgba({rgb},0.15);font-size:0.85rem'>{escape(i)}</span>"
        for i in items)


def sample_files(folder, suffixes):
    return sorted(f for f in folder.glob("*") if f.suffix.lower() in suffixes) if folder.exists() else []


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    method_label = st.radio(
        "Semantic similarity method",
        ["TF-IDF (fast)", "Embeddings (MiniLM, slower)"],
        key="method",
        help="Embeddings compare meaning, not just words. They need sentence-transformers to load.")
    method = "embedding" if method_label.startswith("Embeddings") else "tfidf"

    gate = st.checkbox("Relevance gate", value=True,
                       help="Experience and education only count in proportion to skill match, "
                            "so an unrelated candidate cannot score points for free.")

    st.subheader("Score weights")
    w_skills = st.slider("Skills", 0, 100, int(DEFAULT_WEIGHTS["skills"] * 100), 5)
    w_exp = st.slider("Experience", 0, 100, int(DEFAULT_WEIGHTS["experience"] * 100), 5)
    w_edu = st.slider("Education", 0, 100, int(DEFAULT_WEIGHTS["education"] * 100), 5)
    w_sem = st.slider("Semantic match", 0, 100, int(DEFAULT_WEIGHTS["semantic"] * 100), 5)
    total_w = w_skills + w_exp + w_edu + w_sem
    if total_w == 0:
        st.error("All weights are 0 - using the defaults.")
        weights = dict(DEFAULT_WEIGHTS)
    else:
        weights = {"skills": w_skills / total_w, "experience": w_exp / total_w,
                   "education": w_edu / total_w, "semantic": w_sem / total_w}
        if total_w != 100:
            st.caption(f"Weights add up to {total_w}, so they are rescaled to 100%.")
    st.divider()
    st.caption("Uploaded resumes are processed in memory and are not stored.")

# ------------------------------------------------------------------ header
st.title("📄 Automated Resume Analyzer")
st.write("Upload resumes, give a job description, and get ranked candidates with an "
         "explainable **Fit Score** (skills, experience, education, semantic match).")

# ------------------------------------------------------------------ inputs
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("1. Resumes")
    uploads = st.file_uploader("Upload PDF or DOCX resumes", type=["pdf", "docx"],
                               accept_multiple_files=True, key="uploads")
    samples = sample_files(RESUME_DIR, {".pdf", ".docx"})
    use_samples = False
    if samples:
        use_samples = st.checkbox(f"Use the {len(samples)} sample resumes in data/resumes", key="use_samples")

with col_right:
    st.subheader("2. Job description")
    jd_files = sample_files(JD_DIR, {".txt"})
    options = ["Paste text"] + (["Use a sample"] if jd_files else [])
    jd_source = st.radio("Source", options, horizontal=True, key="jd_source")
    if jd_source == "Use a sample":
        choice = st.selectbox("Sample job description", jd_files, format_func=lambda f: f.stem, key="jd_choice")
        jd_text = st.text_area("Job description (you can edit it)", choice.read_text(encoding="utf-8"),
                               height=230, key=f"jd_text_{choice.stem}")
    else:
        jd_text = st.text_area("Paste the job description here", height=260, key="jd_text_paste",
                               placeholder="Job Title: Data Scientist\nRequirements:\n- Python, SQL, Scikit-Learn\n"
                                           "- 2+ years of experience\n- Bachelor's degree in Computer Science")

analyze = st.button("🔍 Analyze candidates", type="primary", key="analyze")

# ------------------------------------------------------------------ run the analysis
if analyze:
    files = [(u.name, u.getvalue()) for u in uploads]
    if use_samples:
        files += [(f.name, f.read_bytes()) for f in samples]

    if not files:
        st.warning("Please upload at least one resume (or tick the sample resumes).")
    elif not jd_text.strip():
        st.warning("Please provide a job description.")
    else:
        with st.spinner("Reading resumes and scoring candidates..."):
            parsed, problems = [], []
            for name, data in files:
                try:
                    p = parse_upload(name, data)
                except Exception as e:                      # one bad file must not stop the rest
                    problems.append(f"{name}: {type(e).__name__}")
                    continue
                if len(p["raw_text"]) < 100:
                    problems.append(f"{name}: no readable text (scanned image?)")
                    continue
                parsed.append(p)

            if parsed:
                results = score_candidates(parsed, jd_text, method=method, weights=weights, relevance_gate=gate)
                st.session_state["results"] = results
                st.session_state["parsed"] = {p["source_file"]: p for p in parsed}
                st.session_state["jd"] = parse_jd(jd_text)
                st.session_state["requested_method"] = method
                st.session_state["problems"] = problems
            else:
                st.session_state.pop("results", None)
                st.error("None of the files could be read.")
                for p in problems:
                    st.write("-", p)

# ------------------------------------------------------------------ show results
if "results" in st.session_state:
    results = st.session_state["results"]
    parsed_by_file = st.session_state["parsed"]
    jd = st.session_state["jd"]

    st.divider()
    if st.session_state.get("requested_method") == "embedding" and results[0]["method"] != "embedding":
        st.warning("Embeddings could not be loaded on this machine, so TF-IDF was used instead.")
    for problem in st.session_state.get("problems", []):
        st.warning(f"Skipped {problem}")

    st.subheader(f"Job: {jd['title'] or 'Untitled'}")
    if not jd["required_skills"] and not jd["preferred_skills"]:
        st.error("No known skills were found in this job description, so the skill score is 0. "
                 "Add skills to data/skills.csv or mention them in the text.")
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown("**Required skills:** " + chips(jd["required_skills"], "match"), unsafe_allow_html=True)
        if jd["preferred_skills"]:
            st.markdown("**Nice to have:** " + chips(jd["preferred_skills"], "inferred"), unsafe_allow_html=True)
    with c2:
        st.markdown(f"**Min. experience:** {jd['min_years'] if jd['min_years'] is not None else 'not stated'}")
        st.markdown(f"**Min. education:** {jd['min_education'] or 'not stated'}")

    tab_rank, tab_detail, tab_json = st.tabs(["🏆 Ranking", "👤 Candidate details", "🧾 Parsed data"])

    # ---- ranking table
    with tab_rank:
        df = pd.DataFrame([{
            "Rank": i + 1,
            "Candidate": r["name"],
            "Fit score": r["fit_score"],
            "Skills %": r["breakdown"]["skills"],
            "Experience %": r["breakdown"]["experience"],
            "Education %": r["breakdown"]["education"],
            "Semantic %": r["breakdown"]["semantic"],
            "Matched skills": len(r["matched_skills"]) + len(r["matched_inferred"]),
            "Missing required": ", ".join(r["missing_required"]) or "-",
            "File": r["file"],
        } for i, r in enumerate(results)])
        st.dataframe(
            df, hide_index=True,
            column_config={"Fit score": st.column_config.ProgressColumn(
                "Fit score", min_value=0, max_value=100, format="%.1f")})
        st.bar_chart(df.set_index("Candidate")["Fit score"])
        st.download_button("⬇️ Download ranking (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="ranking.csv", mime="text/csv")

    # ---- one candidate in detail
    with tab_detail:
        idx = st.selectbox("Choose a candidate", range(len(results)), key="detail_idx",
                           format_func=lambda i: f"#{i + 1}  {results[i]['name']}  -  {results[i]['fit_score']}")
        r = results[idx]
        p = parsed_by_file[r["file"]]

        m1, m2, m3 = st.columns(3)
        m1.metric("Fit score", f"{r['fit_score']} / 100")
        m2.metric("Experience", f"{p['experience_years']} years")
        m3.metric("Highest education", p["highest_education"] or "not found")
        st.info(explain(r))

        st.markdown("##### Score breakdown")
        for label, key in [("Skills", "skills"), ("Experience", "experience"),
                           ("Education", "education"), ("Semantic match", "semantic")]:
            value = r["breakdown"][key]
            st.write(f"{label} (weight {weights[key] * 100:.0f}%): **{value}%**")
            st.progress(min(1.0, max(0.0, value / 100)))

        st.markdown("##### Skills")
        st.markdown("✅ **Matched:** " + chips(r["matched_skills"], "match"), unsafe_allow_html=True)
        st.markdown("🔹 **Inferred (not written, but implied):** " + chips(r["matched_inferred"], "inferred"),
                    unsafe_allow_html=True)
        st.markdown("❌ **Missing (required):** " + chips(r["missing_required"], "missing"), unsafe_allow_html=True)
        if r["missing_preferred"]:
            st.markdown("➖ **Missing (nice to have):** " + chips(r["missing_preferred"], "missing"),
                        unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            st.markdown("##### Contact")
            for k, v in p["contact"].items():
                st.write(f"**{k.title()}:** {v or '-'}")
            st.markdown("##### Education")
            if p["education"]:
                for e in p["education"]:
                    gpa_text = f" - GPA {e['gpa']}" if e["gpa"] else ""
                    st.write(f"- {e['degree']} in {e['field'] or '-'}, {e['institution'] or '-'} "
                             f"({e['year'] or '-'}){gpa_text}")
            else:
                st.write("Not found")
        with right:
            st.markdown("##### Experience")
            if p["experience"]:
                for j in p["experience"]:
                    st.write(f"- **{j['title'] or '-'}**, {j['company'] or '-'} ({j['duration']})")
            else:
                st.write("No dated work experience found")
            st.markdown("##### Projects")
            for item in p["projects"] or ["Not found"]:
                st.write(f"- {item}")

    # ---- parsed JSON
    with tab_json:
        idx2 = st.selectbox("Choose a candidate", range(len(results)), key="json_idx",
                            format_func=lambda i: f"#{i + 1}  {results[i]['name']}")
        p2 = dict(parsed_by_file[results[idx2]["file"]])
        raw = p2.pop("raw_text")
        st.json(p2)
        st.download_button("⬇️ Download JSON", json.dumps(p2, indent=2, ensure_ascii=False).encode("utf-8"),
                           file_name=Path(p2["source_file"]).stem + ".json", mime="application/json")
        with st.expander("Show extracted text"):
            st.text(raw)