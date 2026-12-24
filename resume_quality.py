import re
def calculate_resume_quality(resume_text, resume_skills):

    score = 0
    suggestions = []

    text = resume_text.lower()

    # Contact Information
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
    phone_pattern = r'\b(?:\+91[-\s]?)?[6-9]\d{9}\b'

    if re.search(email_pattern, resume_text):
        score += 15
    else:
        suggestions.append("Add a professional email address.")

    if re.search(phone_pattern, resume_text):
        score += 15
    else:
        suggestions.append("Add a valid phone number.")

    # Education
    education_keywords = [
        "education", "bca", "b.tech", "btech",
        "mca", "m.tech", "mba", "degree",
        "bachelor", "master", "university", "college"
    ]

    if any(keyword in text for keyword in education_keywords):
        score += 15
    else:
        suggestions.append("Add your education details.")

    # Experience
    experience_keywords = [
        "experience", "internship", "intern",
        "work experience", "professional experience", "worked"
    ]

    if any(keyword in text for keyword in experience_keywords):
        score += 15
    else:
        suggestions.append("Add internship or work experience if available.")

    # Skills
    if len(resume_skills) >= 5:
        score += 20
    elif len(resume_skills) >= 3:
        score += 15
    elif len(resume_skills) >= 1:
        score += 10
    else:
        suggestions.append("Add relevant technical skills.")

    # Projects
    project_keywords = [
        "project", "projects", "developed",
        "built", "application", "system"
    ]

    if any(keyword in text for keyword in project_keywords):
        score += 10
    else:
        suggestions.append("Add relevant projects to your resume.")

    # Content Length
    word_count = len(resume_text.split())

    if word_count >= 300:
        score += 10
    else:
        suggestions.append(
            "Add more relevant content to make your resume more complete."
        )

    return score, suggestions 