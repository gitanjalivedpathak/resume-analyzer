import importlib

libraries = {
    "pdfplumber": "PDF reading",
    "docx": "DOCX reading (python-docx)",
    "spacy": "NLP",
    "sklearn": "scikit-learn",
    "pandas": "data handling",
    "numpy": "numbers",
    "streamlit": "web app",
    "sentence_transformers": "embeddings",
}

print("Checking libraries...\n")
all_ok = True
for module, purpose in libraries.items():
    try:
        importlib.import_module(module)
        print(f"  [OK]      {module:<25} ({purpose})")
    except ImportError:
        print(f"  [MISSING] {module:<25} ({purpose})")
        all_ok = False

print("\nChecking spaCy language model...")
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    doc = nlp("John Smith worked at Google in California.")
    print("  [OK]      en_core_web_sm loaded")
    print("  Entities found:", [(ent.text, ent.label_) for ent in doc.ents])
except Exception as e:
    print("  [MISSING] en_core_web_sm ->", e)
    all_ok = False

print("\n" + ("All set! You are ready for Day 2." if all_ok else "Fix the missing items above, then run this again."))