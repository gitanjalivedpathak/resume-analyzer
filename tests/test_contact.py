"""Run with:  python -m tests.test_contact"""
from src.contact import extract_email, extract_phone, extract_linkedin, extract_github, extract_name
from src.clean import clean_text


def run():
    assert extract_email("Mail me: john.doe+cv@mail.co.in now") == "john.doe+cv@mail.co.in"
    assert extract_email("no email here") is None

    assert extract_phone("Call +91 98765 43210") == "+91 98765 43210"
    assert extract_phone("Phone: (555) 123-4567") == "(555) 123-4567"
    assert extract_phone("+1-555-019-2000") == "+1-555-019-2000"
    assert extract_phone("Studied 2019 - 2023 at XYZ") is None      # years are not phones
    assert extract_phone("CGPA 8.4 batch 2024") is None

    assert extract_linkedin("see https://www.linkedin.com/in/john-doe/ ok") == "https://www.linkedin.com/in/john-doe"
    assert extract_github("github.com/john-doe") == "github.com/john-doe"

    assert extract_name("Rahul Sharma\nrahul@x.com") == "Rahul Sharma"
    assert extract_name("RESUME\nPRIYA PATIL\n+91 99999 99999") == "Priya Patil"

    assert clean_text("\u201cHello\u201d \u2022  world\u00a0\u00a0!") == '"Hello" - world !'
    print("All tests passed!")


if __name__ == "__main__":
    run()