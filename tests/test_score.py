from src.jd import parse_jd, parse_required_education, parse_required_years
from src.score import DEFAULT_WEIGHTS, education_component, experience_component, relevance_factor, skill_component


def fake_candidate(skills, inferred=(), years=0.0, edu=None):
    return {"skills": list(skills), "inferred_skills": list(inferred),
            "experience_years": years, "highest_education": edu}


def run():
    assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-9            # weights add up to 100%

    # --- reading the job description
    assert parse_required_years("1-3 years of experience in data science") == 1
    assert parse_required_years("3+ years of experience") == 3
    assert parse_required_years("0-2 years of experience") == 0
    assert parse_required_years("minimum 5 years experience") == 5
    assert parse_required_years("no experience needed") is None
    assert parse_required_education("Bachelor's or Master's degree in CS") == "Bachelor"
    assert parse_required_education("Master's degree required") == "Master"
    assert parse_required_education("Degree in any field") is None

    jd = parse_jd("Job Title: Data Scientist\nStrong in Python and SQL\nKnowledge of Tableau is a plus")
    assert jd["title"] == "Data Scientist"
    assert jd["required_skills"] == ["Python", "SQL"]
    assert jd["preferred_skills"] == ["Tableau"]

    # --- skill component: required counts 1, preferred counts 0.5
    jd = {"required_skills": ["Python", "SQL"], "preferred_skills": ["Tableau"]}
    s, matched, inferred, miss_req, miss_pre = skill_component(fake_candidate(["Python", "SQL", "Tableau"]), jd)
    assert s == 1.0 and miss_req == [] and miss_pre == []
    s, matched, inferred, miss_req, miss_pre = skill_component(fake_candidate(["Python"], inferred=["SQL"]), jd)
    assert abs(s - 2 / 2.5) < 1e-9 and inferred == ["SQL"] and miss_pre == ["Tableau"]
    s, *_ = skill_component(fake_candidate([]), jd)
    assert s == 0.0

    # --- experience
    assert experience_component(fake_candidate([], years=3), {"min_years": 3}) == 1.0
    assert experience_component(fake_candidate([], years=1.5), {"min_years": 3}) == 0.5
    assert experience_component(fake_candidate([], years=10), {"min_years": 3}) == 1.0   # no extra reward
    assert experience_component(fake_candidate([], years=0), {"min_years": 0}) == 1.0
    assert experience_component(fake_candidate([], years=0), {"min_years": None}) == 1.0

    # --- education
    assert education_component(fake_candidate([], edu="Master"), {"min_education": "Bachelor"}) == 1.0
    assert education_component(fake_candidate([], edu="Bachelor"), {"min_education": "Master"}) == 0.5
    assert education_component(fake_candidate([], edu="Diploma"), {"min_education": "Master"}) == 0.0
    assert education_component(fake_candidate([], edu=None), {"min_education": "Bachelor"}) == 0.0
    assert education_component(fake_candidate([], edu=None), {"min_education": None}) == 1.0

    # --- relevance gate
    assert relevance_factor(0.0) == 0.0
    assert relevance_factor(0.25) == 0.5
    assert relevance_factor(0.5) == 1.0
    assert relevance_factor(0.9) == 1.0

    print("All scoring tests passed!")


if __name__ == "__main__":
    run()