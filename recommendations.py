# =========================
# RESUME RECOMMENDATIONS
# =========================

def generate_recommendations(
    resume_skills,
    jd_skills,
    quality_score,
    missing_skills
):

    recommendations = []

    # Missing skills
    if missing_skills:

        recommendations.append(
            "Add relevant missing skills: "
            + ", ".join(missing_skills)
        )

    # Resume quality
    if quality_score < 60:

        recommendations.append(
            "Improve the overall quality and completeness of your resume."
        )

    elif quality_score < 80:

        recommendations.append(
            "Your resume is good, but adding more relevant details can improve it."
        )

    else:

        recommendations.append(
            "Your resume has a strong overall structure and quality."
        )

    # Skill match
    if jd_skills:

        match_percentage = (
            len(resume_skills) / len(jd_skills)
        ) * 100

        if match_percentage < 50:

            recommendations.append(
                "Focus on developing more skills mentioned in the job description."
            )

        elif match_percentage < 80:

            recommendations.append(
                "Try to strengthen your experience with the required job skills."
            )

        else:

            recommendations.append(
                "Your technical skills align well with the job requirements."
            )

    # Projects
    recommendations.append(
        "Add projects that demonstrate the skills required for the target job."
    )

    return recommendations