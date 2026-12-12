import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.clean import clean_text, normalize_for_matching


# ---------------------------------------------------------------- text preparation
def profile_text(parsed):
    """A short summary of a parsed resume, used for embeddings.

    Embedding models read only the first ~256 words, so we feed them the
    important parts instead of the whole resume.
    """
    parts = []
    if parsed.get("summary"):
        parts.append(parsed["summary"])
    skills = parsed.get("skills", []) + parsed.get("inferred_skills", [])
    if skills:
        parts.append("Skills: " + ", ".join(skills) + ".")
    for job in parsed.get("experience", []):
        parts.append(f"{job.get('title') or ''} at {job.get('company') or ''}.")
    for edu in parsed.get("education", [])[:1]:
        parts.append(f"{edu.get('degree') or ''} in {edu.get('field') or ''}.")
    if parsed.get("projects"):
        parts.append("Projects: " + " ".join(parsed["projects"]))
    return " ".join(parts)


# ---------------------------------------------------------------- method 1: TF-IDF
def tfidf_similarity(resume_texts, jd_text):
    """Cosine similarity (0 to 1) between each resume and the job description.

    TF-IDF turns each text into numbers: a word gets a high value when it is
    frequent in this document but rare in the others.
    """
    docs = [normalize_for_matching(jd_text)] + [normalize_for_matching(t) for t in resume_texts]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(docs)
    scores = cosine_similarity(matrix[0], matrix[1:])[0]
    return [min(1.0, max(0.0, float(s))) for s in scores]   # clip tiny rounding errors


# ---------------------------------------------------------------- method 2: embeddings
_MODEL = None


def get_embedding_model(name="all-MiniLM-L6-v2"):
    """Load the sentence-transformer model once (downloads ~90 MB the first time)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(name)
    return _MODEL


def embeddings_available():
    try:
        get_embedding_model()
        return True
    except Exception as e:
        print(f"[WARN] Embeddings not available: {type(e).__name__}: {str(e)[:150]}")
        return False


def embedding_similarity(resume_texts, jd_text):
    """Cosine similarity using sentence embeddings. Returns None if the model cannot load."""
    try:
        model = get_embedding_model()
    except Exception:
        return None
    vectors = model.encode([clean_text(jd_text)] + [clean_text(t) for t in resume_texts],
                           normalize_embeddings=True, show_progress_bar=False)
    scores = cosine_similarity(vectors[0:1], vectors[1:])[0]
    return [min(1.0, max(0.0, float(s))) for s in scores]


# ---------------------------------------------------------------- ranking
def rank_candidates(parsed_list, jd_text, method="tfidf"):
    """Return a list of (parsed_resume, score) sorted from best to worst.

    method: 'tfidf' or 'embedding'
    """
    if method == "embedding":
        scores = embedding_similarity([profile_text(p) for p in parsed_list], jd_text)
        if scores is None:
            raise RuntimeError("Embedding model is not available - use method='tfidf'")
    else:
        scores = tfidf_similarity([p["raw_text"] for p in parsed_list], jd_text)
    return sorted(zip(parsed_list, scores), key=lambda x: x[1], reverse=True)