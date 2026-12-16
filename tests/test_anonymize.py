from pathlib import Path

from src.anonymize import anon_label, anonymize_results, redact_parsed
from src.extract import extract_text
from src.parse import parse_resume
from src.score import score_candidates

JD = extract_text(Path("data/job_descriptions/data_analyst.txt"))
FILES = ["sneha_kulkarni_data_analyst.pdf", "rahul_sharma_data_scientist.pdf"]


def _parsed():
    return [parse_resume(Path("data/resumes") / f) for f in FILES]


def test_label_is_stable_and_hides_name():
    p = _parsed()[0]
    assert anon_label(p) == anon_label(p)
    assert "Sneha" not in anon_label(p)


def test_results_have_no_names():
    parsed = _parsed()
    by_file = {p["source_file"]: p for p in parsed}
    shown = anonymize_results(score_candidates(parsed, JD), by_file)
    assert all(r["name"].startswith("Candidate ") for r in shown)


def test_redacted_copy_has_no_identity_and_original_untouched():
    p = _parsed()[0]
    red = redact_parsed(p)
    blob = str(red).lower()
    for secret in ("sneha", "kulkarni", "@", "linkedin.com", "github.com"):
        assert secret not in blob
    assert p["contact"]["email"] is not None


def test_scores_do_not_depend_on_the_name():
    """Blank out every identifying field and the Fit Scores stay exactly the same."""
    parsed = _parsed()
    base = {r["file"]: r["fit_score"] for r in score_candidates(parsed, JD)}
    for p in parsed:
        p["contact"] = {"name": "X", "email": None, "phone": None, "linkedin": None, "github": None}
    blind = {r["file"]: r["fit_score"] for r in score_candidates(parsed, JD)}
    assert base == blind


if __name__ == "__main__":
    test_label_is_stable_and_hides_name()
    test_results_have_no_names()
    test_redacted_copy_has_no_identity_and_original_untouched()
    test_scores_do_not_depend_on_the_name()
    print("anonymize tests passed")