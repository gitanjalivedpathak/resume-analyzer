
from datetime import date

from src.education import extract_education, highest_education
from src.experience import extract_experience, extract_stated_experience
from src.inference import infer_skills
from src.sections import split_sections

TODAY = date(2026, 12, 12)


def test_sections():
    text = "John Doe\njohn@x.com\nSKILLS:\nPython, SQL\nWork Experience\nDev, ABC | Jan 2020 - Dec 2021\nEducation & Qualifications\nB.Tech in CS"
    s = split_sections(text)
    assert s["header"].startswith("John Doe")
    assert s["skills"] == "Python, SQL"
    assert "ABC" in s["experience"]
    assert "B.Tech" in s["education"]
    # A normal sentence must not be mistaken for a heading
    assert "experience" not in split_sections("Hello\nI have experience in sales")


def test_education():
    e = extract_education("B.Tech in Computer Science, Savitribai Phule Pune University (2024) - 8.4 CGPA")[0]
    assert e["level"] == "Bachelor" and e["field"] == "Computer Science"
    assert e["institution"] == "Savitribai Phule Pune University"
    assert e["year"] == 2024 and e["gpa"] == 8.4

    e = extract_education("M.Tech in Artificial Intelligence, IIT Hyderabad (2021) - 9.1 CGPA")[0]
    assert e["level"] == "Master" and e["institution"] == "IIT Hyderabad"

    e = extract_education("Bachelor of Technology in Information Technology\nUniversity of Mumbai\n2018 - 2022\nCGPA: 7.9")[0]
    assert e["level"] == "Bachelor" and e["institution"] == "University of Mumbai"
    assert e["year"] == 2022 and e["gpa"] == 7.9

    both = extract_education("M.Sc. in Data Science, Christ University (2022)\nB.Sc. in Maths, XYZ College (2020)")
    assert highest_education(both) == "Master"

    # 'MS Excel' must not become a Master's degree outside the Education section
    assert extract_education("Skilled in MS Excel and BE careful", in_education_section=False) == []


def test_experience():
    jobs, yrs = extract_experience("Data Intern, Infosys | Jun 2023 - Dec 2023\n- Built models", today=TODAY)
    assert yrs == 0.6 and jobs[0]["title"] == "Data Intern" and jobs[0]["company"] == "Infosys"

    _, yrs = extract_experience("Dev, A | Jan 2020 - Dec 2021", today=TODAY)
    assert yrs == 2.0

    _, yrs = extract_experience("Dev, A | Jan 2022 - Present", today=TODAY)
    assert yrs == 5.0                                              # Jan 2022 .. Dec 2026

    # Overlapping jobs are counted once
    _, yrs = extract_experience("Dev, A | Jan 2020 - Dec 2020\nDev, B | Jun 2020 - Dec 2021", today=TODAY)
    assert yrs == 2.0

    _, yrs = extract_experience("- led a team\n- shipped features", today=TODAY)
    assert yrs == 0

    assert extract_stated_experience("Engineer with 3 years of experience in ML") == 3.0
    assert extract_stated_experience("fresh graduate") is None


def test_inference():
    inf = infer_skills(["Pandas", "NumPy", "Scikit-Learn", "MySQL"])
    assert "Python" in inf and "Machine Learning" in inf and "SQL" in inf
    assert "Python" not in infer_skills(["Python", "Pandas"])     # already listed -> not "inferred"


if __name__ == "__main__":
    test_sections(); test_education(); test_experience(); test_inference()
    print("All Day 5 tests passed!")