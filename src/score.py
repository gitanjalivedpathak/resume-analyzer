from src.education import LEVEL_RANK
from src.jd import parse_jd
from src.match import embedding_similarity, profile_text, tfidf_similarity

DEFAULT_WEIGHTS = {"skills": 0.40, "experience": 0.30, "education": 0.20, "semantic": 0.10}

# Raw similarity of a GOOD match is far below 1.0 (TF-IDF ~0.2-0.3, embeddings ~0.5-0.7).
# We divide by these numbers so a good match gets a semantic score near 1.0.
# They are calibration constants chosen by looking at sample results - say so in your report.
SEMANTIC_SCALE = {"tfidf": 0.30, "embedding": 0.60}

PREFERRED_WEIGHT = 0.5      # a 'nice to have' skill counts half as much as a required one

# Relevance gate: years of experience and a degree only count in proportion to how well the
# skills match. With 50% skill match (or more) they count fully; with 0% they count for nothing.
# Without this, a candidate with no matching skills would still get ~50 points for free.
RELEVANCE_FULL = 0.5


# ---------------------------------------------------------------- the four components
def skill_component(candidate, jd):
    """Return (score 0-1, matched_explicit, matched_inferred, missing_required, missing_preferred)."""
    explicit = set(candidate["skills"])
    inferred = set(candidate["inferred_skills"])
    required, preferred = set(jd["required_skills"]), set(jd["preferred_skills"])

    def split(wanted):
        return wanted & explicit, (wanted & inferred) - explicit, wanted - explicit - inferred

    req_exp, req_inf, req_missing = split(required)
    pre_exp, pre_inf, pre_missing = split(preferred)

    total = len(required) + PREFERRED_WEIGHT * len(preferred)
    got = (len(req_exp) + len(req_inf)) + PREFERRED_WEIGHT * (len(pre_exp) + len(pre_inf))
    score = got / total if total else 0.0
    return (score, sorted(req_exp | pre_exp), sorted(req_inf | pre_inf),
            sorted(req_missing), sorted(pre_missing))


def experience_component(candidate, jd):
    """Full marks when the candidate has at least the asked years; otherwise a proportion."""
    need = jd["min_years"]
    if not need:                       # nothing asked (None) or 0 years asked
        return 1.0
    return min(1.0, candidate["experience_years"] / need)


def education_component(candidate, jd):
    """1.0 if the level is met, 0.5 if one level below, else 0."""
    need = jd["min_education"]
    if not need:
        return 1.0
    have = candidate["highest_education"]
    if not have:
        return 0.0
    gap = LEVEL_RANK[need] - LEVEL_RANK[have]
    return 1.0 if gap <= 0 else (0.5 if gap == 1 else 0.0)


def relevance_factor(skill_score):
    """0 when no skills match, 1 when at least RELEVANCE_FULL of the skills match."""
    return min(1.0, skill_score / RELEVANCE_FULL)


def semantic_component(raw_similarity, method):
    return min(1.0, raw_similarity / SEMANTIC_SCALE[method])


# ---------------------------------------------------------------- put it together
def score_candidates(parsed_list, jd_text, method="tfidf", weights=None, relevance_gate=True):
    """Score every candidate against one job description.

    Returns a list of result dictionaries, best candidate first.
    Set relevance_gate=False to see the plain formula (useful for your report).
    """
    weights = weights or DEFAULT_WEIGHTS
    jd = parse_jd(jd_text)

    if method == "embedding":
        raw = embedding_similarity([profile_text(p) for p in parsed_list], jd_text)
        if raw is None:
            print("[WARN] Embeddings not available, using TF-IDF instead")
            method = "tfidf"
    if method == "tfidf":
        raw = tfidf_similarity([p["raw_text"] for p in parsed_list], jd_text)

    results = []
    for cand, sim in zip(parsed_list, raw):
        s_skill, matched, matched_inf, miss_req, miss_pre = skill_component(cand, jd)
        gate = relevance_factor(s_skill) if relevance_gate else 1.0
        parts = {
            "skills": s_skill,
            "experience": experience_component(cand, jd) * gate,
            "education": education_component(cand, jd) * gate,
            "semantic": semantic_component(sim, method),
        }
        fit = 100 * sum(weights[k] * parts[k] for k in weights)
        results.append({
            "name": cand["contact"]["name"] or cand["source_file"],
            "file": cand["source_file"],
            "fit_score": round(fit, 1),
            "breakdown": {k: round(v * 100, 1) for k, v in parts.items()},
            "raw_similarity": round(sim, 3),
            "matched_skills": matched,
            "matched_inferred": matched_inf,
            "missing_required": miss_req,
            "missing_preferred": miss_pre,
            "experience_years": cand["experience_years"],
            "required_years": jd["min_years"],
            "education": cand["highest_education"],
            "required_education": jd["min_education"],
            "method": method,
        })
    results.sort(key=lambda r: r["fit_score"], reverse=True)
    return results


def explain(result):
    """One readable sentence about why a candidate got this score."""
    need = len(result["matched_skills"]) + len(result["matched_inferred"]) + len(result["missing_required"]) + len(result["missing_preferred"])
    got = len(result["matched_skills"]) + len(result["matched_inferred"])
    parts = [f"Matches {got} of {need} wanted skills"]
    if result["required_years"]:
        parts.append(f"{result['experience_years']} yrs experience vs {result['required_years']:g} asked")
    if result["required_education"]:
        parts.append(f"education: {result['education'] or 'not found'} vs {result['required_education']} asked")
    if result["missing_required"]:
        parts.append("missing: " + ", ".join(result["missing_required"]))
    return "; ".join(parts) + "."