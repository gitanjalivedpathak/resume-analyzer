from src.skills import extract_skills


def run():
    # Synonyms map to one standard name
    assert "Scikit-Learn" in extract_skills("Used sklearn for models")
    assert "JavaScript" in extract_skills("Wrote JS and vanilla javascript")
    assert "Node.js" in extract_skills("Built APIs with NodeJS")
    assert "Natural Language Processing" in extract_skills("Worked on NLP tasks")

    # Special characters
    assert "C++" in extract_skills("Skills: C++, Python")
    assert "C#" in extract_skills("Developed in C# and .NET")

    # No false matches inside longer words
    s = extract_skills("I know MySQL and JavaScript")
    assert "SQL" not in s, s          # 'sql' inside 'mysql'
    assert "Java" not in s, s         # 'java' inside 'javascript'
    assert "MySQL" in s and "JavaScript" in s

    # Case does not matter
    assert "Python" in extract_skills("PYTHON and python")

    # Profile links are not skills
    assert "GitHub" not in extract_skills("Contact: github.com/rahul and a@b.com")
    assert "GitHub" in extract_skills("Version control with Git and GitHub")

    # Nothing found
    assert extract_skills("I enjoy cooking and travel") == []
    print("All skill tests passed!")


if __name__ == "__main__":
    run()