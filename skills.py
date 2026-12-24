# =========================
# SKILLS LIST
# =========================

SKILLS = [
    "python",
    "java",
    "sql",
    "machine learning",
    "data analysis",
    "deep learning",
    "tensorflow",
    "pandas",
    "numpy",
    "flask",
    "django",
    "aws",
    "docker",
    "kubernetes",
    "power bi",
    "excel"
]


# =========================
# EXTRACT SKILLS
# =========================

def extract_skills(text):

    text = text.lower()

    found_skills = []

    for skill in SKILLS:

        if skill in text:
            found_skills.append(skill)

    return found_skills