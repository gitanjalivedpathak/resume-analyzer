import re
import unicodedata

# Fancy characters -> plain equivalents
REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',  # smart quotes
    "\u2013": "-", "\u2014": "-", "\u2212": "-",                   # dashes
    "\u2022": "-", "\u25cf": "-", "\u25aa": "-", "\u25a0": "-",   # bullets
    "\u2023": "-", "\u00b7": "-", "\uf0b7": "-", "\u2219": "-",
    "\u00a0": " ", "\u200b": "",                                   # odd spaces
}


def clean_text(text):
    """Light cleaning. Keeps line breaks, because we need them to find sections.

    Use this version for extracting emails, phones, sections and skills.
    """
    if not text:
        return ""
    text = re.sub(r"\(cid:\d+\)", "-", text)
    text = unicodedata.normalize("NFKC", text)
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)   # drop remaining non-ASCII symbols
    text = re.sub(r"[ \t]+", " ", text)            # many spaces -> one
    text = re.sub(r" *\n *", "\n", text)           # trim around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)         # many blank lines -> one
    return text.strip()


def normalize_for_matching(text):
    """Heavy cleaning for similarity scoring (Day 6): lowercase, no symbols."""
    text = clean_text(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # remove URLs
    text = re.sub(r"\S+@\S+", " ", text)                  # remove emails
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)           # keep + # . for c++, c#, node.js
    text = re.sub(r"\s+", " ", text)
    return text.strip()


_nlp = None

def lemmatize(text):
    """Reduce words to base form with spaCy: 'managing' -> 'manage'."""
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    doc = _nlp(text)
    return " ".join(tok.lemma_ for tok in doc if not tok.is_space)