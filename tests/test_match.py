from src.match import tfidf_similarity


def run():
    jd = "Looking for a Python developer with Django and PostgreSQL experience"
    resumes = [
        "Python developer. Built Django apps with PostgreSQL databases.",   # relevant
        "Pastry chef with ten years of bakery and cake decoration experience.",  # unrelated
        jd,                                                                  # identical
    ]
    s = tfidf_similarity(resumes, jd)
    assert s[2] > 0.99, s                  # identical text -> about 1.0
    assert s[0] > s[1], s                  # relevant beats unrelated
    assert s[1] < 0.1, s                   # unrelated is close to 0
    assert all(0 <= x <= 1 for x in s)     # scores stay between 0 and 1
    print("All matching tests passed!")


if __name__ == "__main__":
    run()