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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.extract import extract_text
from src.anonymize import anonymize_results, redact_parsed
from src.jd import parse_jd
from src.parse import parse_text
from src.score import DEFAULT_WEIGHTS, explain, score_candidates

st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")

RESUME_DIR = ROOT / "data" / "resumes"
JD_DIR = ROOT / "data" / "job_descriptions"

PRESETS = {                      # (skills, experience, education, semantic)
    "Balanced (default)": (40, 30, 20, 10),
    "Skills first": (60, 20, 10, 10),
    "Experience first": (30, 45, 15, 10),
    "Fresher friendly": (55, 10, 25, 10),
}
WEIGHT_KEYS = ("w_skills", "w_exp", "w_edu", "w_sem")
BAR_COLORS = {"skills": "#4F46E5", "experience": "#0EA5E9", "education": "#10B981", "semantic": "#F59E0B"}
AVATAR_COLORS = ["#4F46E5", "#7C3AED", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899", "#14B8A6", "#EF4444"]

# ------------------------------------------------------------------ styling
CSS = """
<style>
:root{--ink:#0F172A;--muted:#64748B;--line:#E2E8F0;--brand:#4F46E5;}
html,body,[class*="css"]{font-family:Inter,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
#MainMenu{visibility:hidden;}
footer{visibility:hidden;}
[data-testid="stAppDeployButton"]{display:none;}
.stDeployButton{display:none;}
.block-container{padding-top:4.2rem;padding-bottom:3rem;max-width:1180px;}
[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid var(--line);}
.hero{background:linear-gradient(120deg,#4F46E5 0%,#7C3AED 58%,#EC4899 130%);border-radius:22px;padding:34px 38px;color:#fff;box-shadow:0 14px 34px rgba(79,70,229,.28);margin-bottom:24px;}
.hero h1{margin:0 0 8px 0;font-size:2.15rem;font-weight:800;letter-spacing:-.6px;color:#fff;padding:0;}
.hero p{margin:0;opacity:.93;font-size:1.04rem;max-width:780px;color:#fff;line-height:1.55;}
.pill{display:inline-block;padding:4px 13px;margin:16px 8px 0 0;border-radius:999px;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.38);font-size:.8rem;color:#fff;}
.section-title{font-size:1.2rem;font-weight:800;margin:30px 0 12px 0;color:var(--ink);letter-spacing:-.2px;}
.card-title{font-size:1.02rem;font-weight:700;color:var(--ink);margin:0 0 4px 0;}
.card-sub{font-size:.88rem;color:var(--muted);margin:0 0 8px 0;}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 20px;box-shadow:0 1px 3px rgba(15,23,42,.06);color:var(--ink);height:100%;}
.step-num{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border-radius:10px;background:#EEF2FF;color:var(--brand);font-weight:800;margin-bottom:10px;}
.step-t{font-weight:700;margin-bottom:4px;color:var(--ink);}
.step-d{color:var(--muted);font-size:.9rem;line-height:1.5;}
.kpi{background:#fff;border:1px solid var(--line);border-radius:16px;padding:16px 18px;box-shadow:0 1px 3px rgba(15,23,42,.06);}
.kpi-label{font-size:.78rem;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);font-weight:700;}
.kpi-value{font-size:1.9rem;font-weight:800;color:var(--ink);line-height:1.2;margin-top:4px;}
.kpi-sub{font-size:.85rem;color:var(--muted);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.ring{border-radius:50%;display:flex;align-items:center;justify-content:center;flex:none;}
.ring-in{border-radius:50%;background:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;color:var(--ink);}
.verdict{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.78rem;font-weight:700;border:1px solid;}
.avatar{display:inline-flex;align-items:center;justify-content:center;border-radius:50%;color:#fff;font-weight:800;flex:none;}
.podium{text-align:center;position:relative;padding-top:20px;}
.podium-rank{position:absolute;top:12px;left:16px;font-weight:800;color:var(--muted);font-size:.95rem;}
.podium-name{font-weight:800;font-size:1.08rem;margin:10px 0 2px 0;color:var(--ink);}
.podium-ring{display:flex;justify-content:center;margin:14px 0 10px 0;}
.podium-stats{display:flex;justify-content:center;flex-wrap:wrap;gap:6px;margin-top:12px;}
.stat{background:#F1F5F9;border-radius:8px;padding:3px 10px;font-size:.8rem;color:#334155;font-weight:600;}
.chip{display:inline-block;padding:3px 11px;margin:3px 6px 3px 0;border-radius:999px;font-size:.84rem;font-weight:600;border:1px solid;}
.chip.match{background:#ECFDF5;color:#047857;border-color:#A7F3D0;}
.chip.inferred{background:#EFF6FF;color:#1D4ED8;border-color:#BFDBFE;}
.chip.missing{background:#FEF2F2;color:#B91C1C;border-color:#FECACA;}
.chip.pref{background:#FFFBEB;color:#B45309;border-color:#FDE68A;}
.chip.neutral{background:#F1F5F9;color:#334155;border-color:#E2E8F0;}
.none{color:#94A3B8;font-size:.9rem;}
.bar-row{margin:12px 0;}
.bar-head{display:flex;justify-content:space-between;font-size:.92rem;color:var(--ink);margin-bottom:5px;}
.bar-head em{font-style:normal;color:var(--muted);font-size:.8rem;margin-left:6px;}
.bar-track{height:10px;background:#E2E8F0;border-radius:999px;overflow:hidden;}
.bar-fill{height:100%;border-radius:999px;}
.profile{display:flex;align-items:center;gap:20px;flex-wrap:wrap;}
.profile-main{flex:1;min-width:240px;}
.profile-name{font-size:1.5rem;font-weight:800;color:var(--ink);margin-bottom:6px;}
.why{background:#EEF2FF;border-left:4px solid var(--brand);border-radius:10px;padding:12px 16px;color:#312E81;font-size:.95rem;margin:14px 0 4px 0;}
.tl-item{display:flex;gap:12px;margin:10px 0;}
.tl-dot{width:10px;height:10px;border-radius:50%;background:var(--brand);margin-top:6px;flex:none;}
.tl-t{font-weight:700;color:var(--ink);}
.tl-s{color:var(--muted);font-size:.88rem;}
.bullet{margin:6px 0;color:#334155;font-size:.93rem;}
.jd-meta{display:flex;gap:26px;flex-wrap:wrap;margin-top:10px;font-size:.9rem;color:#334155;}
.alert{border-radius:12px;padding:12px 16px;margin:8px 0;font-size:.92rem;border:1px solid;}
.alert.warn{background:#FFFBEB;border-color:#FDE68A;color:#92400E;}
.alert.err{background:#FEF2F2;border-color:#FECACA;color:#991B1B;}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:6px;}
.brand-logo{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,#4F46E5,#7C3AED);display:flex;align-items:center;justify-content:center;font-size:1.3rem;}
.brand-name{font-weight:800;font-size:1.05rem;color:var(--ink);line-height:1.2;}
.brand-sub{font-size:.8rem;color:var(--muted);}
.formula{font-size:.86rem;color:#334155;line-height:1.7;}
.cmp{width:100%;table-layout:fixed;border-collapse:collapse;font-size:.9rem;}
.cmp th{text-align:left;color:var(--ink);font-size:.92rem;padding:8px 10px;border-bottom:2px solid var(--line);}
.cmp td{padding:10px;border-bottom:1px solid #F1F5F9;vertical-align:top;color:#334155;}
.cmp .cmp-l{color:var(--muted);font-weight:600;width:104px;}
.cmp td,.cmp th{word-wrap:break-word;}
.cmp .chip{font-size:.72rem;padding:2px 7px;margin:2px 3px 2px 0;}
.cmp .verdict{font-size:.72rem;padding:2px 8px;}
.tall{min-height:300px;}
.mid{min-height:190px;}
.footer{text-align:center;color:#94A3B8;font-size:.82rem;margin-top:44px;padding-top:18px;border-top:1px solid var(--line);}
button[data-baseweb="tab"]{font-weight:700;font-size:.98rem;}
button[kind="primary"],[data-testid="stBaseButton-primary"]{background:linear-gradient(120deg,#4F46E5,#7C3AED)!important;border:none!important;border-radius:12px!important;padding:.6rem 1.8rem!important;font-weight:700!important;color:#fff!important;box-shadow:0 8px 20px rgba(79,70,229,.35)!important;}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px;}
</style>
"""


def H(s):
    """Join lines so Markdown never mistakes indented HTML for a code block."""
    return " ".join(line.strip() for line in s.strip().splitlines())


def md(s):
    st.markdown(H(s), unsafe_allow_html=True)


def verdict(score):
    if score >= 75:
        return "Strong match", "#16A34A", "#F0FDF4"
    if score >= 55:
        return "Good match", "#2563EB", "#EFF6FF"
    if score >= 35:
        return "Partial match", "#D97706", "#FFFBEB"
    return "Weak match", "#DC2626", "#FEF2F2"


def verdict_pill(score):
    label, color, bg = verdict(score)
    return f'<span class="verdict" style="color:{color};background:{bg};border-color:{color}55">{label}</span>'


def ring(score, size=88):
    _, color, _ = verdict(score)
    deg = max(0.0, min(100.0, score)) * 3.6
    inner = size - 18
    return (f'<div class="ring" style="width:{size}px;height:{size}px;'
            f'background:conic-gradient({color} {deg}deg,#E2E8F0 0deg)">'
            f'<div class="ring-in" style="width:{inner}px;height:{inner}px;font-size:{size * 0.28:.0f}px">{score:.0f}</div></div>')


def avatar(name, size=44):
    initials = "".join(w[0] for w in str(name).split()[:2]).upper() or "?"
    color = AVATAR_COLORS[sum(map(ord, str(name))) % len(AVATAR_COLORS)]
    return (f'<div class="avatar" style="width:{size}px;height:{size}px;background:{color};'
            f'font-size:{size * 0.38:.0f}px">{escape(initials)}</div>')


def chips(items, kind):
    if not items:
        return '<span class="none">none</span>'
    return "".join(f'<span class="chip {kind}">{escape(i)}</span>' for i in items)


def bar(label, weight, value, color):
    value = max(0.0, min(100.0, value))
    return (f'<div class="bar-row"><div class="bar-head"><span>{label}<em>weight {weight:.0f}%</em></span>'
            f'<b>{value:.0f}%</b></div><div class="bar-track"><div class="bar-fill" style="width:{value}%;background:{color}"></div></div></div>')


def kpi(label, value, sub=""):
    return (f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{escape(str(sub))}</div></div>')


def section(title):
    md(f'<div class="section-title">{title}</div>')


def sample_files(folder, suffixes):
    return sorted(f for f in folder.glob("*") if f.suffix.lower() in suffixes) if folder.exists() else []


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


def radar_chart(selected):
    labels = ["Skills", "Experience", "Education", "Semantic"]
    keys = ["skills", "experience", "education", "semantic"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4.8, 4.4), subplot_kw={"polar": True})
    for r, color in zip(selected, ["#4F46E5", "#10B981", "#F59E0B", "#EC4899"]):
        vals = [r["breakdown"][k] for k in keys]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, linewidth=2.2, label=r["name"])
        ax.fill(angles, vals, color=color, alpha=0.13)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, color="#334155")
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=7, color="#94A3B8")
    ax.grid(color="#E2E8F0")
    ax.spines["polar"].set_color("#E2E8F0")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fig.tight_layout()
    return fig


def apply_preset():
    for key, value in zip(WEIGHT_KEYS, PRESETS[st.session_state["preset"]]):
        st.session_state[key] = value


# ------------------------------------------------------------------ page setup
st.markdown(H(CSS), unsafe_allow_html=True)
for key, value in zip(WEIGHT_KEYS, PRESETS["Balanced (default)"]):
    st.session_state.setdefault(key, value)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    md('<div class="brand"><div class="brand-logo">📄</div><div><div class="brand-name">Resume Analyzer</div>'
       '<div class="brand-sub">NLP-powered candidate screening</div></div></div>')
    st.divider()

    st.markdown("**Matching engine**")
    method_label = st.radio(
        "Semantic similarity", ["TF-IDF (fast)", "Embeddings (MiniLM, slower)"], key="method",
        label_visibility="collapsed",
        help="Embeddings compare meaning, not just words. They need sentence-transformers to load.")
    method = "embedding" if method_label.startswith("Embeddings") else "tfidf"
    gate = st.checkbox("Relevance gate", value=True,
                       help="Experience and education only count in proportion to skill match, "
                            "so an unrelated candidate cannot score points for free.")
    st.checkbox("Anonymize candidates", key="anonymize",
                help="Blind screening: hides names, contact details and file names. "
                     "Scores do not change, because the Fit Score never uses them.")

    st.markdown("**Scoring**")
    st.selectbox("Weight preset", list(PRESETS), key="preset", on_change=apply_preset)
    with st.expander("Fine-tune weights"):
        w_skills = st.slider("Skills", 0, 100, step=5, key="w_skills")
        w_exp = st.slider("Experience", 0, 100, step=5, key="w_exp")
        w_edu = st.slider("Education", 0, 100, step=5, key="w_edu")
        w_sem = st.slider("Semantic match", 0, 100, step=5, key="w_sem")
    total_w = w_skills + w_exp + w_edu + w_sem
    if total_w == 0:
        st.error("All weights are 0 - using the defaults.")
        weights = dict(DEFAULT_WEIGHTS)
    else:
        weights = {"skills": w_skills / total_w, "experience": w_exp / total_w,
                   "education": w_edu / total_w, "semantic": w_sem / total_w}
        if total_w != 100:
            st.caption(f"Weights add up to {total_w}, so they are rescaled to 100%.")

    with st.expander("How is the score calculated?"):
        md('<div class="formula"><b>Fit score</b> = weighted sum of four parts:<br>'
           '• <b>Skills</b>: required skills matched (nice-to-have count half)<br>'
           '• <b>Experience</b>: years vs. years asked<br>'
           '• <b>Education</b>: degree level vs. level asked<br>'
           '• <b>Semantic</b>: how similar the texts are<br><br>'
           'The <b>relevance gate</b> scales experience and education by skill match.</div>')
    st.divider()
    st.caption("🔒 Uploaded resumes are processed in memory and are not stored.")

# ------------------------------------------------------------------ hero
md("""
<div class="hero">
<h1>Automated Resume Analyzer</h1>
<p>Turn unstructured resumes into structured data, rank candidates against a job description,
and see exactly why each candidate scored the way they did.</p>
<span class="pill">PDF &amp; DOCX parsing</span><span class="pill">Skill ontology</span>
<span class="pill">TF-IDF &amp; embeddings</span><span class="pill">Explainable Fit Score</span>
</div>
""")

# ------------------------------------------------------------------ inputs
col_left, col_right = st.columns(2, gap="large")

with col_left:
    with st.container(border=True):
        md('<div class="card-title">1 · Resumes</div><div class="card-sub">Upload one or many PDF or DOCX files.</div>')
        uploads = st.file_uploader("Upload resumes", type=["pdf", "docx"], accept_multiple_files=True,
                                   key="uploads", label_visibility="collapsed")
        samples = sample_files(RESUME_DIR, {".pdf", ".docx"})
        use_samples = False
        if samples:
            use_samples = st.checkbox(f"Use the {len(samples)} sample resumes in data/resumes", key="use_samples")
        md('<div class="card-sub" style="margin-top:8px">ℹ️ Scanned, image-only PDFs have no text and are skipped '
           '(OCR is future scope).</div>')

with col_right:
    with st.container(border=True):
        md('<div class="card-title">2 · Job description</div><div class="card-sub">Paste a job post or start from a sample.</div>')
        jd_files = sample_files(JD_DIR, {".txt"})
        options = ["Paste text"] + (["Use a sample"] if jd_files else [])
        jd_source = st.radio("Source", options, horizontal=True, key="jd_source", label_visibility="collapsed")
        if jd_source == "Use a sample":
            choice = st.selectbox("Sample job description", jd_files, format_func=lambda f: f.stem.replace("_", " ").title(),
                                  key="jd_choice")
            jd_text = st.text_area("Job description (you can edit it)", choice.read_text(encoding="utf-8"),
                                   height=150, key=f"jd_text_{choice.stem}")
        else:
            jd_text = st.text_area("Paste the job description here", height=185, key="jd_text_paste",
                                   placeholder="Job Title: Data Scientist\nRequirements:\n- Python, SQL, Scikit-Learn\n"
                                               "- 2+ years of experience\n- Bachelor's degree in Computer Science")

_, mid, _ = st.columns([1, 1, 1])
with mid:
    analyze = st.button("🔍  Analyze candidates", type="primary", key="analyze")

# ------------------------------------------------------------------ run the analysis
if analyze:
    files = [(u.name, u.getvalue()) for u in uploads]
    if use_samples:
        files += [(f.name, f.read_bytes()) for f in samples]

    if not files:
        md('<div class="alert warn">Please upload at least one resume, or tick the sample resumes.</div>')
    elif not jd_text.strip():
        md('<div class="alert warn">Please provide a job description.</div>')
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
                st.session_state["results"] = score_candidates(parsed, jd_text, method=method, weights=weights,
                                                               relevance_gate=gate)
                st.session_state["parsed"] = {p["source_file"]: p for p in parsed}
                st.session_state["jd"] = parse_jd(jd_text)
                st.session_state["requested_method"] = method
                st.session_state["problems"] = problems
                st.session_state["used_weights"] = dict(weights)
            else:
                st.session_state.pop("results", None)
                md('<div class="alert err">None of the files could be read.</div>')
                for p in problems:
                    st.write("-", p)

# ------------------------------------------------------------------ empty state
if "results" not in st.session_state:
    section("How it works")
    c1, c2, c3 = st.columns(3, gap="medium")
    steps = [("1", "Upload resumes", "Add PDF or DOCX files. Text is extracted, cleaned and split into sections."),
             ("2", "Describe the job", "Paste a job description. Required and nice-to-have skills, years and degree are detected."),
             ("3", "Get explainable results", "Candidates are ranked with a Fit Score, plus matched and missing skills.")]
    for col, (n, t, d) in zip((c1, c2, c3), steps):
        with col:
            md(f'<div class="card"><div class="step-num">{n}</div><div class="step-t">{t}</div><div class="step-d">{d}</div></div>')
    md('<div class="alert warn" style="margin-top:18px">💡 <b>Quick start:</b> tick <i>Use the sample resumes</i>, '
       'choose <i>Use a sample</i> job description, then click <b>Analyze candidates</b>.</div>')

# ------------------------------------------------------------------ results
if "results" in st.session_state:
    results = st.session_state["results"]
    parsed_by_file = st.session_state["parsed"]
    jd = st.session_state["jd"]
    used_w = st.session_state.get("used_weights", weights)
    anon = st.session_state.get("anonymize", False)
    if anon:
        results = anonymize_results(results, parsed_by_file)

    section("Results")
    if st.session_state.get("requested_method") == "embedding" and results[0]["method"] != "embedding":
        md('<div class="alert warn">Embeddings could not be loaded on this machine, so TF-IDF was used instead.</div>')
    if anon:
        md('<div class="alert warn">🕶️ <b>Anonymous mode:</b> names, contact details and file names are hidden. '
           'Scores are unchanged.</div>')
    for problem in st.session_state.get("problems", []):
        if anon:
            problem = "one file could not be read"      # file names can contain the candidate's name
        md(f'<div class="alert warn">Skipped <b>{escape(problem)}</b></div>')

    # ---- KPI cards
    scores = [r["fit_score"] for r in results]
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        md(kpi("Candidates", len(results), "analyzed"))
    with k2:
        md(kpi("Best fit", f"{scores[0]:.0f}", results[0]["name"]))
    with k3:
        md(kpi("Average fit", f"{np.mean(scores):.0f}", f"median {np.median(scores):.0f}"))
    with k4:
        strong = sum(s >= 75 for s in scores)
        md(kpi("Strong matches", strong, "score of 75 or more"))

    # ---- job summary
    md(f"""
    <div class="card" style="margin-top:16px">
    <div class="card-title">🎯 {escape(jd['title'] or 'Untitled job')}</div>
    <div style="margin-top:8px"><b style="font-size:.88rem">Required skills</b><br>{chips(jd['required_skills'], 'match')}</div>
    {f'<div style="margin-top:6px"><b style="font-size:.88rem">Nice to have</b><br>{chips(jd["preferred_skills"], "pref")}</div>' if jd['preferred_skills'] else ''}
    <div class="jd-meta"><span>💼 <b>Experience:</b> {f"{jd['min_years']:g}+ years" if jd['min_years'] else 'no minimum'}</span>
    <span>🎓 <b>Education:</b> {jd['min_education'] or 'not stated'}</span></div>
    </div>
    """)
    if not jd["required_skills"] and not jd["preferred_skills"]:
        md('<div class="alert err">No known skills were found in this job description, so the skill score is 0. '
           'Add skills to data/skills.csv or mention them in the text.</div>')

    # ---- top candidates
    section("Top candidates")
    top = results[:3]
    cols = st.columns(len(top), gap="medium")
    medals = ["🥇", "🥈", "🥉"]
    for i, (col, r) in enumerate(zip(cols, top)):
        wanted = len(r["matched_skills"]) + len(r["matched_inferred"]) + len(r["missing_required"]) + len(r["missing_preferred"])
        got = len(r["matched_skills"]) + len(r["matched_inferred"])
        years = parsed_by_file[r["file"]]["experience_years"]
        with col:
            md(f"""
            <div class="card podium">
            <div class="podium-rank">{medals[i]} #{i + 1}</div>
            <div style="display:flex;justify-content:center">{avatar(r['name'], 52)}</div>
            <div class="podium-name">{escape(r['name'])}</div>
            {verdict_pill(r['fit_score'])}
            <div class="podium-ring">{ring(r['fit_score'], 96)}</div>
            <div class="podium-stats"><span class="stat">🎯 {got}/{wanted} skills</span>
            <span class="stat">💼 {years:g} yrs</span>
            <span class="stat">🎓 {escape(r['education'] or 'n/a')}</span></div>
            </div>
            """)

    md('<div style="height:16px"></div>')
    tab_rank, tab_detail, tab_compare, tab_json = st.tabs(
        ["🏆 Ranking", "👤 Candidate profile", "⚖️ Compare", "🧾 Parsed data"])

    # ---- ranking table
    with tab_rank:
        df = pd.DataFrame([{
            "Rank": i + 1,
            "Candidate": r["name"],
            "Verdict": verdict(r["fit_score"])[0],
            "Fit score": r["fit_score"],
            "Skills %": r["breakdown"]["skills"],
            "Experience %": r["breakdown"]["experience"],
            "Education %": r["breakdown"]["education"],
            "Semantic %": r["breakdown"]["semantic"],
            "Missing required": ", ".join(r["missing_required"]) or "-",
            "File": r["file"],
        } for i, r in enumerate(results)])
        if anon:
            df = df.drop(columns="File")
        st.dataframe(
            df, hide_index=True,
            column_config={"Fit score": st.column_config.ProgressColumn(
                "Fit score", min_value=0, max_value=100, format="%.1f")})
        st.download_button("⬇️ Download ranking (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="ranking.csv", mime="text/csv")

    # ---- one candidate in detail
    with tab_detail:
        idx = st.selectbox("Choose a candidate", range(len(results)), key="detail_idx",
                           format_func=lambda i: f"#{i + 1}  {results[i]['name']}  -  {results[i]['fit_score']}")
        r = results[idx]
        p = parsed_by_file[r["file"]]
        c = p["contact"]

        contact_chips = ""
        for icon, val in (("✉️", c.get("email")), ("📞", c.get("phone")), ("🔗", c.get("linkedin")), ("💻", c.get("github"))):
            if val and not anon:
                contact_chips += f'<span class="chip neutral">{icon} {escape(val)}</span>'
        md(f"""
        <div class="card"><div class="profile">
        {avatar(r['name'], 68)}
        <div class="profile-main"><div class="profile-name">{escape(r['name'])}</div>
        {verdict_pill(r['fit_score'])}<div style="margin-top:8px">{contact_chips}</div></div>
        {ring(r['fit_score'], 108)}
        </div>
        <div class="why">💡 {escape(explain(r))}</div></div>
        """)

        md('<div style="height:14px"></div>')
        left, right = st.columns([1, 1], gap="large")
        with left:
            bars = "".join(bar(lbl, used_w[key] * 100, r["breakdown"][key], BAR_COLORS[key]) for lbl, key in
                           [("Skills", "skills"), ("Experience", "experience"),
                            ("Education", "education"), ("Semantic match", "semantic")])
            md(f'<div class="card tall"><div class="card-title">Score breakdown</div>{bars}</div>')
        with right:
            md(f"""
            <div class="card tall"><div class="card-title">Skills</div>
            <div style="margin-top:8px"><b style="font-size:.85rem">✅ Matched</b><br>{chips(r['matched_skills'], 'match')}</div>
            <div style="margin-top:10px"><b style="font-size:.85rem">🔹 Inferred (implied, not written)</b><br>{chips(r['matched_inferred'], 'inferred')}</div>
            <div style="margin-top:10px"><b style="font-size:.85rem">❌ Missing (required)</b><br>{chips(r['missing_required'], 'missing')}</div>
            {f'<div style="margin-top:10px"><b style="font-size:.85rem">➖ Missing (nice to have)</b><br>{chips(r["missing_preferred"], "pref")}</div>' if r['missing_preferred'] else ''}
            </div>
            """)

        st.write("")
        e_col, x_col, p_col = st.columns(3, gap="medium")
        with e_col:
            items = ""
            for e in p["education"]:
                sub = " · ".join(str(v) for v in (e["institution"], e["year"], f"GPA {e['gpa']}" if e["gpa"] else None) if v)
                items += (f'<div class="tl-item"><div class="tl-dot"></div><div><div class="tl-t">'
                          f'{escape(e["degree"])}{" in " + escape(e["field"]) if e["field"] else ""}</div>'
                          f'<div class="tl-s">{escape(sub)}</div></div></div>')
            md(f'<div class="card mid"><div class="card-title">🎓 Education</div>{items or "<span class=none>Not found</span>"}</div>')
        with x_col:
            items = "".join(
                f'<div class="tl-item"><div class="tl-dot"></div><div><div class="tl-t">{escape(j["title"] or "-")}</div>'
                f'<div class="tl-s">{escape(j["company"] or "-")} · {escape(j["duration"])}</div></div></div>'
                for j in p["experience"])
            md(f'<div class="card mid"><div class="card-title">💼 Experience · {p["experience_years"]:g} yrs</div>'
               f'{items or "<span class=none>No dated work experience found</span>"}</div>')
        with p_col:
            items = "".join(f'<div class="bullet">• {escape(x)}</div>' for x in p["projects"])
            md(f'<div class="card mid"><div class="card-title">🚀 Projects</div>{items or "<span class=none>Not found</span>"}</div>')

    # ---- compare candidates
    with tab_compare:
        picked = st.multiselect("Choose 2 to 4 candidates", range(len(results)), key="compare_idx",
                                default=list(range(min(3, len(results)))), max_selections=4,
                                format_func=lambda i: f"#{i + 1}  {results[i]['name']}")
        if len(picked) < 2:
            md('<div class="alert warn">Pick at least two candidates to compare them.</div>')
        else:
            chosen = [results[i] for i in picked]
            cl, cr = st.columns([1, 1], gap="large")
            with cl:
                fig = radar_chart(chosen)
                st.pyplot(fig)
                plt.close(fig)
            with cr:
                def cmp_row(label, cells):
                    return f'<tr><td class="cmp-l">{label}</td>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
                head = "".join(f"<th>{escape(r['name'])}</th>" for r in chosen)
                body = "".join([
                    cmp_row("Fit score", [f"<b>{r['fit_score']:.1f}</b><br>{verdict_pill(r['fit_score'])}" for r in chosen]),
                    cmp_row("Skills match", [f"{r['breakdown']['skills']:.0f}%" for r in chosen]),
                    cmp_row("Experience", [f"{parsed_by_file[r['file']]['experience_years']:g} yrs" for r in chosen]),
                    cmp_row("Education", [escape(r["education"] or "n/a") for r in chosen]),
                    cmp_row("Skills matched", [str(len(r["matched_skills"]) + len(r["matched_inferred"])) for r in chosen]),
                    cmp_row("Missing required", [chips(r["missing_required"], "missing") for r in chosen]),
                ])
                md(f'<div class="card"><table class="cmp"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>')

    # ---- parsed JSON
    with tab_json:
        idx2 = st.selectbox("Choose a candidate", range(len(results)), key="json_idx",
                            format_func=lambda i: f"#{i + 1}  {results[i]['name']}")
        p2 = dict(redact_parsed(parsed_by_file[results[idx2]["file"]]) if anon
                  else parsed_by_file[results[idx2]["file"]])
        raw = p2.pop("raw_text")
        st.json(p2)
        st.download_button("⬇️ Download JSON", json.dumps(p2, indent=2, ensure_ascii=False).encode("utf-8"),
                           file_name=Path(p2["source_file"]).stem + ".json", mime="application/json")
        with st.expander("Show extracted text"):
            st.text(raw)

md('<div class="footer">Built with Python · spaCy · scikit-learn · Streamlit<br>'
   'Decision-support tool: a human should always review the final hiring decision.</div>')