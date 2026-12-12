# If ANY skill on the right is present, the skill on the left is inferred.
INFERENCE_RULES = {
    "Python": ["Pandas", "NumPy", "SciPy", "Scikit-Learn", "Django", "Flask", "FastAPI", "PyTorch",
               "TensorFlow", "Keras", "Matplotlib", "Seaborn", "spaCy", "NLTK", "Streamlit",
               "Jupyter", "XGBoost", "Gensim", "Airflow"],
    "JavaScript": ["React", "Angular", "Vue.js", "Next.js", "Node.js", "Express", "jQuery", "TypeScript"],
    "HTML": ["React", "Angular", "Vue.js", "Next.js", "Bootstrap", "Tailwind CSS"],
    "CSS": ["Bootstrap", "Tailwind CSS", "React", "Angular", "Vue.js"],
    "SQL": ["MySQL", "PostgreSQL", "SQLite", "Oracle"],
    "Machine Learning": ["Scikit-Learn", "XGBoost", "LightGBM", "Random Forest", "Decision Trees",
                         "SVM", "TensorFlow", "PyTorch", "Keras"],
    "Deep Learning": ["TensorFlow", "PyTorch", "Keras", "CNN", "RNN", "Neural Networks"],
    "Natural Language Processing": ["spaCy", "NLTK", "Gensim", "Named Entity Recognition",
                                    "Sentiment Analysis", "Text Classification", "TF-IDF", "Word Embeddings"],
    "Data Analysis": ["Pandas", "Power BI", "Tableau"],
    "Data Visualization": ["Matplotlib", "Seaborn", "Plotly", "Tableau", "Power BI", "Looker"],
    "Computer Vision": ["OpenCV"],
    "Git": ["GitHub", "GitLab"],
    "Docker": ["Kubernetes"],
    "REST API": ["Flask", "FastAPI", "Django", "Express", "Spring Boot"],
}


def infer_skills(explicit_skills):
    """Return a sorted list of skills implied by the explicit ones (not already listed)."""
    have = set(explicit_skills)
    inferred = {skill for skill, triggers in INFERENCE_RULES.items()
                if skill not in have and have.intersection(triggers)}
    return sorted(inferred)


def explain_inference(explicit_skills):
    """Return {inferred_skill: [skills that triggered it]} - useful to show in the app."""
    have = set(explicit_skills)
    out = {}
    for skill, triggers in INFERENCE_RULES.items():
        if skill in have:
            continue
        hit = sorted(have.intersection(triggers))
        if hit:
            out[skill] = hit
    return out