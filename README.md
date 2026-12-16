# 📄 Resume Analyzer & Candidate Ranking System

An NLP-based tool that reads resumes (PDF / DOCX), extracts structured information, compares every candidate with a job description, and ranks them with an **explainable Fit Score**, so a recruiter can see *why* a candidate ranks where they do, not just a number.

> **Presented by:** Gitanjali Gajanan Vedpathak  
> **Email:** gvedpathak2007@gmail.com

---

## 📸 Screenshots

> Add your screenshots to `docs/screenshots/` using the file names below, and they will appear here.

| Upload & Job Description | Ranked Candidates |
|---|---|
| ![Upload](docs/screenshots/01_upload.png) | ![Ranking](docs/screenshots/02_ranking.png) |

| Candidate Details (matched / missing skills) | Compare & Radar Chart |
|---|---|
| ![Details](docs/screenshots/03_details.png) | ![Compare](docs/screenshots/04_compare.png) |

| Anonymous (blind screening) mode | Parsed JSON |
|---|---|
| ![Anonymous](docs/screenshots/05_anonymous.png) | ![JSON](docs/screenshots/06_json.png) |

---

## 🎯 Problem Statement

For a single opening, a recruiter may receive hundreds of resumes in different formats and layouts. Screening them by hand is slow and inconsistent. Plain keyword search misses synonyms (`JS` vs `JavaScript`) and gives no explanation, and a candidate's name can introduce unconscious bias.

## ✅ Proposed Solution

| Feature | What it does |
|---|---|
| **Resume parsing** | Extracts text from PDF and DOCX and turns it into structured JSON (contact details, sections, skills, education, experience). |
| **Skill extraction** | Matches text against a library of 140+ skills with synonyms (`js → JavaScript`, `sklearn → scikit-learn`) and infers related skills (e.g. *pandas + numpy ⇒ Python*). |
| **Semantic matching** | Compares resume and job description with TF-IDF cosine similarity, or with `all-MiniLM-L6-v2` sentence embeddings. |
| **Fit Score (0–100)** | Combines skills, experience, education and semantic similarity into one score. |
| **Explainability** | Shows matched and missing skills (required vs preferred) for every candidate. |
| **Blind screening** | An *Anonymize candidates* toggle hides names, contact details and file names. |
| **Export** | Download the ranking as CSV and any parsed resume as JSON. |

---

## 🧩 How It Works

```mermaid
flowchart LR
    A[Resumes<br/>PDF / DOCX] --> B[Text extraction<br/>pdfplumber / python-docx]
    B --> C[Cleaning &<br/>section splitting]
    C --> D[Information extraction<br/>contact, skills,<br/>education, experience]
    D --> E[(Structured JSON)]
    J[Job description] --> K[JD parser<br/>required vs preferred skills]
    E --> M[Matching engine<br/>TF-IDF / MiniLM]
    K --> M
    M --> S[Fit Score engine]
    S --> U[Streamlit dashboard<br/>ranking, explanations,<br/>anonymize, export]
```

1. **Extract** – read text from each PDF/DOCX file (scanned image-only files are detected and skipped).
2. **Clean & structure** – normalise whitespace and symbols, split the resume by headings (Education, Experience, Skills, Projects).
3. **Extract information** – regex for email, phone, LinkedIn and GitHub; synonym table for skills; rules for degree level and years of experience.
4. **Match** – compare the resume with the job description (TF-IDF or sentence embeddings).
5. **Score & rank** – compute the Fit Score, list matched and missing skills, and sort the candidates.

### Fit Score

```
Fit Score = 40% Skills + 30% Experience + 20% Education + 10% Semantic similarity
```

* **Preferred skills** count half as much as **required** skills.
* **Relevance gate** – experience and education only count in proportion to the skill match, so a candidate with no matching skills cannot collect points for free.
* The weights can be changed in the sidebar (presets or sliders).
* `SEMANTIC_SCALE` in `src/score.py` rescales raw similarity (a good TF-IDF match is only about 0.2–0.3). These constants were chosen by inspecting sample results.

---

## 🛠️ Technology Used

| Area | Tools |
|---|---|
| Language & file handling | Python 3, `pdfplumber`, `python-docx`, `re` (regex) |
| NLP & machine learning | `spaCy`, `scikit-learn` (TF-IDF, cosine similarity), `sentence-transformers` (`all-MiniLM-L6-v2`) |
| App & visualization | `Streamlit`, `pandas`, `matplotlib` |
| Quality & tooling | `pytest`, Git & GitHub |

---

## 📁 Project Structure

```
resume-analyzer/
├── app/
│   └── ui.py                  # Streamlit application
├── src/
│   ├── extract.py             # PDF / DOCX → raw text
│   ├── clean.py               # text cleaning
│   ├── contact.py             # name, email, phone, LinkedIn, GitHub
│   ├── sections.py            # split resume by headings
│   ├── skills.py              # skill matching with synonyms
│   ├── inference.py           # inferred skills (pandas + numpy ⇒ Python)
│   ├── education.py           # degree and highest education level
│   ├── experience.py          # years of experience from date ranges
│   ├── parse.py               # full resume → structured JSON
│   ├── jd.py                  # job description parser
│   ├── match.py               # TF-IDF and embedding similarity
│   ├── score.py               # Fit Score
│   ├── anonymize.py           # blind-screening helpers
│   ├── eval_extraction.py     # extraction accuracy evaluation
│   └── eval_ranking.py        # keyword vs semantic ranking evaluation
├── data/
│   ├── resumes/               # sample resumes
│   ├── job_descriptions/      # 7 sample job descriptions
│   ├── skills.csv             # skill library with synonyms
│   ├── ground_truth.csv       # hand-checked answers for evaluation
│   └── ranking_labels.csv     # hand-made relevance labels
├── tests/                     # pytest tests
├── reports/                   # evaluation results and charts
└── requirements.txt
```

---

## 🚀 Installation & Usage

```bash
# 1. Clone the repository
git clone <your-repository-url>
cd resume-analyzer

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 4. Run the app
streamlit run app/ui.py
```

**Using the app**

1. Upload one or more resumes (PDF/DOCX), or tick *Use the sample resumes*.
2. Pick a sample job description or paste your own.
3. Choose the matching method (TF-IDF or embeddings) and, if you wish, change the weights.
4. Read the ranked table, open a candidate for matched/missing skills, compare candidates, and export the results.

**Run the tests and evaluation**

```bash
python -m pytest tests            # unit tests
python -m src.eval_extraction     # extraction accuracy
python -m src.eval_ranking        # keyword-only vs semantic ranking
```

---

## 📊 Evaluation

### 1. Extraction accuracy (20 hand-labelled resumes)

| Field | Correct | Accuracy |
|---|---|---|
| Name | 20 / 20 | 100 % |
| Email | 20 / 20 | 100 % |
| Phone | 20 / 20 | 100 % |
| LinkedIn | 20 / 20 | 100 % |
| GitHub | 20 / 20 | 100 % |
| Highest education | 20 / 20 | 100 % |
| Years of experience (±0.5 yr, 14 labelled) | 14 / 14 | 100 % |
| **Skills** | – | **Precision 83 %, Recall 100 %, F1 90.7 %** |

*Precision* = of the skills the system found, how many were correct. *Recall* = of the skills that exist, how many the system found.

The hand labels list only the skills written in each Skills section, while the parser searches the whole resume. Many "extra" skills are real mentions in Projects or Experience, so skill precision is a conservative figure. Genuine false positives include "Electronics and **Communication**" (a degree name read as a skill) and a "Cloud and **DevOps**:" heading read as a skill.

### 2. Ranking quality (7 job descriptions, 20 readable resumes)

Relevance labels: 2 = strong fit, 1 = partial fit, 0 = not a fit (`data/ranking_labels.csv`).

| Method | Precision@3 | MRR | nDCG@3 | Best candidate is a strong fit |
|---|---|---|---|---|
| Keyword only (TF-IDF cosine) | 0.905 | 1.00 | 0.969 | 100 % |
| Fit Score (TF-IDF as semantic part) | 0.905 | 1.00 | 0.969 | 100 % |

Run `python -m src.eval_ranking` with the MiniLM model available to add the embedding-based rows (`semantic_only`, `fit_score_embed`) to `reports/ranking_results.csv`.

On this small set, the keyword baseline is already strong, so the two methods tie. A larger and more varied resume set would be needed to separate them.

---

## ⚠️ Limitations

* **Scanned / image-only PDFs** are skipped (no OCR).
* **Multi-column and table layouts** can scramble reading order in some PDFs.
* The **skill library is fixed** (140+ skills); unknown skills are not detected.
* **Weights and `SEMANTIC_SCALE`** are hand-chosen, not learned from data.
* The **labelled set is small** and the same resumes were used while building the parser, so the accuracy figures are optimistic. A separate held-out set is needed for an unbiased estimate.
* **Anonymize mode hides names and contact details only**; skills, colleges or employers can still reveal identity. The Fit Score itself never uses a name.
* The tool is a **screening aid**, not an automatic hiring decision-maker.

## 🔭 Future Scope

* OCR (e.g. Tesseract) for scanned resumes.
* NER / LLM-based extraction for names, employers and job titles.
* Learn the weights from recruiter feedback instead of fixing them by hand.
* A larger skill ontology (e.g. ESCO / O*NET) and multilingual resume support.
* Bias and fairness audit of the scoring.
* Integration with an ATS or email inbox, and deployment (Docker / Streamlit Cloud).

---

## 👩‍💻 Author

**Gitanjali Gajanan Vedpathak**  
📧 gvedpathak2007@gmail.com