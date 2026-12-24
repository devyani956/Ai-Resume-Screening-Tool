import numpy as np 
import re
import json
from collections import Counter
from io import BytesIO
from matcher import get_match_score

import pandas as pd
import streamlit as st

# =========================================================
# OPTIONAL PROJECT MODULES
# =========================================================
try:
    from resume_parser import extract_text
except Exception:
    extract_text = None

# matcher.py is intentionally optional. The app has its own safe
# semantic/NLP matcher so a broken old matcher.py cannot crash the app.
try:
    from matcher import calculate_match_score
except Exception:
    calculate_match_score = None


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AI Resume Screening Tool",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# MASTER SKILL DATABASE
# =========================================================
SKILL_ALIASES = {
    "artificial intelligence": "artificial intelligence",
    "ai/ml": "artificial intelligence",
    "ai ml": "artificial intelligence",
    "machine learning": "machine learning",
    "ml": "machine learning",
    "data analysis": "data analysis",
    "data analytics": "data analysis",
    "data science": "data science",
    "deep learning": "deep learning",
    "natural language processing": "nlp",
    "nlp": "nlp",
    "computer vision": "computer vision",
    "python": "python",
    "java": "java",
    "c++": "c++",
    "c#": "c#",
    "javascript": "javascript",
    "typescript": "typescript",
    "sql": "sql",
    "mysql": "mysql",
    "postgresql": "postgresql",
    "mongodb": "mongodb",
    "oracle": "oracle",
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "opencv": "opencv",
    "flask": "flask",
    "django": "django",
    "fastapi": "fastapi",
    "rest api": "rest api",
    "rest apis": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "api": "rest api",
    "apis": "rest api",
    "git": "git",
    "github": "github",
    "docker": "docker",
    "kubernetes": "kubernetes",
    "aws": "aws",
    "amazon web services": "aws",
    "azure": "azure",
    "gcp": "gcp",
    "google cloud": "gcp",
    "streamlit": "streamlit",
    "power bi": "power bi",
    "powerbi": "power bi",
    "excel": "excel",
    "html": "html",
    "css": "css",
    "react": "react",
    "node.js": "node.js",
    "nodejs": "node.js",
    "linux": "linux",
    "oop": "object-oriented programming",
    "object oriented programming": "object-oriented programming",
    "object-oriented programming": "object-oriented programming",
    "problem solving": "problem solving",
    "analytical thinking": "analytical thinking",
    "communication": "communication",
    "teamwork": "teamwork",
    "software development": "software development",
    "database management": "database management",
    "version control": "version control",
}

DISPLAY_NAMES = {value: value.title() for value in set(SKILL_ALIASES.values())}
DISPLAY_NAMES.update({
    "python": "Python",
    "java": "Java",
    "sql": "SQL",
    "c++": "C++",
    "c#": "C#",
    "nlp": "NLP",
    "aws": "AWS",
    "gcp": "GCP",
    "html": "HTML",
    "css": "CSS",
    "github": "GitHub",
    "git": "Git",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "scikit-learn": "Scikit-Learn",
    "power bi": "Power BI",
    "node.js": "Node.js",
    "object-oriented programming": "Object-Oriented Programming",
    "rest api": "REST APIs",
})

# =========================================================
# TEXT / PDF HELPERS
# =========================================================
def safe_extract_text(uploaded_file):
    if uploaded_file is None:
        return ""

    try:
        uploaded_file.seek(0)
    except Exception:
        pass

    try:
        if extract_text is not None:
            text = extract_text(uploaded_file)
            if text:
                return str(text).strip()
    except Exception:
        pass

    try:
        import pdfplumber

        uploaded_file.seek(0)
        with pdfplumber.open(uploaded_file) as pdf:
            pages = []
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
            return "\n".join(pages).strip()
    except Exception as exc:
        st.error(f"Could not read {getattr(uploaded_file, 'name', 'PDF')}: {exc}")
        return ""


def normalize_text(text):
    text = str(text or "").lower()
    text = text.replace("&", " and ")
    text = text.replace("/", " ")
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_phrase(text, phrase):
    normalized = normalize_text(text)
    phrase_normalized = normalize_text(phrase)
    pattern = r"(?<![a-z0-9])" + re.escape(phrase_normalized) + r"(?![a-z0-9])"
    return bool(re.search(pattern, normalized))


# =========================================================
# SKILL EXTRACTION
# =========================================================
def extract_resume_skills(text):
    normalized = normalize_text(text)
    found = []

    for alias in sorted(SKILL_ALIASES, key=len, reverse=True):
        alias_normalized = normalize_text(alias)
        pattern = r"(?<![a-z0-9])" + re.escape(alias_normalized) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            canonical = SKILL_ALIASES[alias]
            if canonical not in found:
                found.append(canonical)

    return sorted(found, key=lambda x: DISPLAY_NAMES.get(x, x)or x.lower())


def display_skill(skill):
    return DISPLAY_NAMES.get(skill, str(skill).title())


# =========================================================
# NLP / AI MATCHING
# =========================================================
@st.cache_resource(show_spinner=False)
def load_sentence_model():
    """
    Optional semantic model.
    If sentence-transformers is installed and the model is available
    locally/can be downloaded, semantic similarity is used.
    Otherwise the app safely falls back to TF-IDF.
    """
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None

def tfidf_similarity(resume_text, jd_text):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        docs = [str(resume_text or ""), str(jd_text or "")]
        if not all(x.strip() for x in docs):
            return 0.0

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(docs)

        if matrix.shape[1] == 0:
            return 0.0

        return round(float(cosine_similarity(matrix.getrow(0), matrix.getrow(1))[0][0] * 100), 2)
    except Exception:
        return 0.0 
    def semantic_similarity(resume_text, jd_text):  
           model = load_sentence_model()
    if model is None:
        return None
def calculate_nlp_match(resume_text, jd_text):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        resume_text = str(resume_text or "").strip()
        jd_text = str(jd_text or "").strip()

        if not resume_text or not jd_text:
            return 0.0, "NLP unavailable"

        documents = [resume_text, jd_text]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(documents)

        if matrix.shape[1] == 0:
            return 0.0, "NLP unavailable"

        score = cosine_similarity(
            matrix.getrow(0),
            matrix.getrow(1)
        )[0, 0] * 100

        return round(float(score), 2), "TF-IDF NLP"

    except Exception:
        return 0.0, "NLP unavailable"

# =========================================================
# RESUME QUALITY
# =========================================================
def calculate_quality(text, skills):
    text = str(text or "")
    lower = text.lower()
    score = 0
    suggestions = []

    email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    phone_pattern = r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"

    if re.search(email_pattern, text):
        score += 15
    else:
        suggestions.append("Add a professional email address.")

    if re.search(phone_pattern, text):
        score += 15
    else:
        suggestions.append("Add a valid phone number.")

    education_words = [
        "education", "bca", "b.tech", "btech", "mca", "m.tech",
        "mba", "degree", "bachelor", "master", "university", "college"
    ]
    if any(word in lower for word in education_words):
        score += 15
    else:
        suggestions.append("Add education details clearly.")

    experience_words = [
        "experience", "internship", "intern", "work experience",
        "professional experience", "employment"
    ]
    if any(word in lower for word in experience_words):
        score += 15
    else:
        suggestions.append("Add internship/work experience if available.")

    if len(skills) >= 8:
        score += 20
    elif len(skills) >= 5:
        score += 17
    elif len(skills) >= 3:
        score += 12
    elif len(skills) >= 1:
        score += 7
    else:
        suggestions.append("Add relevant technical skills.")

    project_words = [
        "project", "projects", "developed", "built",
        "application", "system", "github"
    ]
    if any(word in lower for word in project_words):
        score += 10
    else:
        suggestions.append("Add 2-3 relevant projects with measurable work.")

    achievement_words = [
        "achievement", "achievements", "award", "awards",
        "hackathon", "certification", "certificate"
    ]
    if any(word in lower for word in achievement_words):
        score += 5
    else:
        suggestions.append("Add relevant certifications, achievements or hackathons if applicable.")

    word_count = len(text.split())
    if 250 <= word_count <= 900:
        score += 5
    elif word_count < 180:
        suggestions.append("Resume text appears short; add relevant evidence and project details.")
    elif word_count > 1200:
        suggestions.append("Consider shortening the resume and removing repetitive content.")

    return min(score, 100), suggestions


# =========================================================
# SECTION ANALYSIS
# =========================================================
def analyze_sections(text):
    lower = str(text or "").lower()

    section_keywords = {
        "Contact Information": [
            "@", "phone", "mobile", "contact", "linkedin", "github"
        ],
        "Professional Summary": [
            "summary", "profile", "objective", "career objective"
        ],
        "Education": [
            "education", "bca", "b.tech", "btech", "mca",
            "degree", "bachelor", "master", "university", "college"
        ],
        "Skills": [
            "skills", "technical skills", "technologies",
            "programming", "tools"
        ],
        "Projects": [
            "project", "projects", "developed", "built",
            "application", "system"
        ],
        "Experience": [
            "experience", "internship", "intern",
            "work experience", "professional experience", "employment"
        ],
        "Certifications": [
            "certification", "certifications",
            "certificate", "certificates"
        ],
        "Achievements": [
            "achievement", "achievements",
            "award", "awards", "hackathon"
        ],
    }

    return {
        section: any(keyword in lower for keyword in keywords)
        for section, keywords in section_keywords.items()
    }


# =========================================================
# KEYWORD ANALYSIS
# =========================================================
def extract_keyword_counts(text):
    normalized = normalize_text(text)
    counts = Counter()

    for alias in sorted(SKILL_ALIASES, key=len, reverse=True):
        alias_normalized = normalize_text(alias)
        pattern = r"(?<![a-z0-9])" + re.escape(alias_normalized) + r"(?![a-z0-9])"
        matches = list(re.finditer(pattern, normalized))
        if matches:
            canonical = SKILL_ALIASES[alias]
            counts[canonical] += len(matches)

    return counts


def keyword_analysis(resume_text, jd_text):
    resume_counts = extract_keyword_counts(resume_text)
    jd_counts = extract_keyword_counts(jd_text)

    resume_keys = set(resume_counts)
    jd_keys = set(jd_counts)

    matched = sorted(
        jd_keys & resume_keys,
        key=lambda x: (-jd_counts[x], display_skill(x).lower()),
    )
    missing = sorted(
        jd_keys - resume_keys,
        key=lambda x: (-jd_counts[x], display_skill(x).lower()),
    )

    return matched, missing, jd_counts


# =========================================================
# EXPERIENCE / PROJECT SIGNALS
# =========================================================
def count_achievement_signals(text):
    lower = str(text or "").lower()

    action_words = [
        "developed", "built", "implemented", "created", "designed",
        "optimized", "automated", "deployed", "improved", "managed"
    ]
    metric_patterns = [
        r"\b\d+%\b",
        r"\b\d+\+?\b",
        r"\b\d+\s*(users|customers|projects|records|days|months)\b"
    ]

    action_count = sum(lower.count(word) for word in action_words)
    metric_count = sum(len(re.findall(pattern, lower)) for pattern in metric_patterns)

    return action_count, metric_count


# =========================================================
# SCORING
# =========================================================
def calculate_overall(match, skill_match, quality, keyword_match):
    return round(
        match * 0.45
        + skill_match * 0.30
        + quality * 0.15
        + keyword_match * 0.10,
        2,
    )


def status(score):
    if score >= 80:
        return "🟢 Highly Recommended"
    if score >= 60:
        return "🟡 Recommended"
    return "🔴 Not Recommended"


def match_verdict(score):
    if score >= 80:
        return "Excellent Resume Match"
    if score >= 60:
        return "Good Resume Match"
    if score >= 40:
        return "Average Resume Match — Needs Improvement"
    return "Poor Resume Match — Needs Improvement"


def quality_verdict(score):
    if score >= 80:
        return "Excellent Resume Quality"
    if score >= 60:
        return "Good Resume Quality"
    return "Average Resume Quality"


# =========================================================
# RECOMMENDATIONS
# =========================================================
def generate_recommendations(result):
    recommendations = []

    missing = result.get("Missing Skills", [])
    if missing:
        names = ", ".join(display_skill(x) for x in missing[:8])
        recommendations.append(
            f"Prioritize these JD skills if you genuinely know them: {names}."
        )

    if result["Match Score"] < 50:
        recommendations.append(
            "Improve alignment between the resume summary, projects, experience and the target JD."
        )
    elif result["Match Score"] < 70:
        recommendations.append(
            "Use clearer evidence of the responsibilities and technologies requested in the JD."
        )
    else:
        recommendations.append(
            "The resume shows good textual alignment with the target job description."
        )

    if result["Skill Match"] < 50:
        recommendations.append(
            "Build practical projects around the most important missing technical skills."
        )
    elif result["Skill Match"] < 80:
        recommendations.append(
            "Strengthen evidence for required skills using project bullets, internships and measurable outcomes."
        )

    if result["Resume Quality"] < 80:
        recommendations.append(
            "Improve resume completeness and section coverage before applying."
        )

    if result["Keyword Match"] < 50:
        recommendations.append(
            "Add relevant JD terminology naturally where it truthfully describes your experience."
        )

    if result["Metric Count"] == 0:
        recommendations.append(
            "Where truthful, add measurable outcomes such as percentages, counts, time saved or performance improvements."
        )

    if not result["Sections"].get("Certifications", False):
        recommendations.append(
            "Add relevant certifications only when you have actually completed them."
        )

    recommendations.append(
        "Use achievement-oriented bullets: action + technology + result."
    )

    return recommendations


# =========================================================
# COMPLETE CANDIDATE ANALYSIS
# ========================================================= 
def analyze_candidate(uploaded_file, jd_text):
    resume_text = safe_extract_text(uploaded_file)

    if not resume_text:
        return None

    resume_skills = extract_resume_skills(resume_text)
    jd_skills = extract_resume_skills(jd_text)

    matched_skills = [s for s in jd_skills if s in resume_skills]
    missing_skills = [s for s in jd_skills if s not in resume_skills]

    skill_match = round(
        len(matched_skills) / len(jd_skills) * 100 if jd_skills else 0,
        2,
    )

    match, match_method = get_match_score(resume_text, jd_text)
    quality, suggestions = calculate_quality(resume_text, resume_skills)

    keyword_matched, keyword_missing, jd_keyword_counts = keyword_analysis(
        resume_text,
        jd_text,
    )

    keyword_match = round(
        len(keyword_matched) / len(keyword_matched + keyword_missing) * 100
        if keyword_matched or keyword_missing
        else 0,
        2,
    )

    sections = analyze_sections(resume_text)
    action_count, metric_count = count_achievement_signals(resume_text)

    overall = calculate_overall(
        match,
        skill_match,
        quality,
        keyword_match,
    )

    result = {
        "Candidate": getattr(uploaded_file, "name", "Candidate"),
        "Resume Text": resume_text,
        "JD Text": jd_text,
        "Resume Skills": resume_skills,
        "JD Skills": jd_skills,
        "Matched Skills": matched_skills,
        "Missing Skills": missing_skills,
        "Skills Found Count": len(resume_skills),
        "Skill Match": skill_match,
        "Match Score": match,
        "Match Method": match_method,
        "Resume Quality": quality,
        "Overall Score": overall,
        "Status": status(overall),
        "Match Verdict": match_verdict(match),
        "Quality Verdict": quality_verdict(quality),
        "Sections": sections,
        "Keyword Matched": keyword_matched,
        "Keyword Missing": keyword_missing,
        "Keyword Match": keyword_match,
        "JD Keyword Counts": jd_keyword_counts,
        "Suggestions": suggestions,
        "Action Count": action_count,
        "Metric Count": metric_count,
    }

    result["Recommendations"] = generate_recommendations(result)
    return result


# =========================================================
# REPORT
# =========================================================
def build_report(result):
    lines = [
        "AI RESUME SCREENING TOOL - CANDIDATE REPORT",
        "=" * 70,
        f"Candidate: {result['Candidate']}",
        "",
        "SCORE BREAKDOWN",
        "-" * 70,
        f"Resume Match Score : {result['Match Score']:.2f}%",
        f"Skill Match        : {result['Skill Match']:.2f}%",
        f"Keyword Match      : {result['Keyword Match']:.2f}%",
        f"Resume Quality     : {result['Resume Quality']}/100",
        f"Overall Score      : {result['Overall Score']:.2f}%",
        f"Candidate Status   : {result['Status']}",
        f"Match Verdict      : {result['Match Verdict']}",
        f"Quality Verdict    : {result['Quality Verdict']}",
        f"Matching Method    : {result['Match Method']}",
        "",
        "MATCHED SKILLS",
        "-" * 70,
        ", ".join(display_skill(x) for x in result["Matched Skills"]) or "None",
        "",
        "MISSING SKILLS",
        "-" * 70,
        ", ".join(display_skill(x) for x in result["Missing Skills"]) or "None",
        "",
        "RESUME SECTIONS",
        "-" * 70,
    ]

    for section, present in result["Sections"].items():
        lines.append(f"{'Present' if present else 'Missing'} - {section}")

    lines += [
        "",
        "KEYWORD ANALYSIS",
        "-" * 70,
        f"Matched keywords: {', '.join(display_skill(x) for x in result['Keyword Matched']) or 'None'}",
        f"Missing keywords: {', '.join(display_skill(x) for x in result['Keyword Missing']) or 'None'}",
        "",
        "ACHIEVEMENT SIGNALS",
        "-" * 70,
        f"Action-oriented terms detected: {result['Action Count']}",
        f"Metrics/numbers detected: {result['Metric Count']}",
        "",
        "IMPROVEMENT SUGGESTIONS",
        "-" * 70,
    ]

    lines += [f"- {x}" for x in result["Suggestions"]] or ["No major suggestions."]

    lines += [
        "",
        "AI/NLP RECOMMENDATIONS",
        "-" * 70,
    ]
    lines += [f"- {x}" for x in result["Recommendations"]]

    return "\n".join(lines)


# =========================================================
# UI HELPERS
# =========================================================
def render_score_cards(result):
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🎯 Resume Match", f"{result['Match Score']:.2f}%")
    c2.metric("🛠️ Skill Match", f"{result['Skill Match']:.2f}%")
    c3.metric("📄 Resume Quality", f"{result['Resume Quality']}/100")
    c4.metric("⭐ Overall Score", f"{result['Overall Score']:.2f}%")

    a, b, c = st.columns(3)
    a.info(f"**Match:** {result['Match Verdict']}")
    b.info(f"**Status:** {result['Status']}")
    c.info(f"**Keywords:** {result['Keyword Match']:.2f}%")

    st.caption(f"Matching engine: {result['Match Method']}")


def render_score_breakdown(result):
    st.subheader("📊 Score Breakdown")

    df = pd.DataFrame({
        "Metric": [
            "Resume Match",
            "Skill Match",
            "Resume Quality",
            "Keyword Match",
            "Overall Score",
        ],
        "Score": [
            result["Match Score"],
            result["Skill Match"],
            result["Resume Quality"],
            result["Keyword Match"],
            result["Overall Score"],
        ],
    }).set_index("Metric")

    st.bar_chart(df)


def render_skill_section(result):
    st.subheader("🛠️ Skill Analysis")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Skills Found", result["Skills Found Count"])
    c2.metric("JD Skills", len(result["JD Skills"]))
    c3.metric("Matched Skills", len(result["Matched Skills"]))
    c4.metric("Missing Skills", len(result["Missing Skills"]))

    left, right = st.columns(2)

    with left:
        st.write("### 🟢 Matched Skills")
        if result["Matched Skills"]:
            for skill in result["Matched Skills"]:
                st.write(f"✅ {display_skill(skill)}")
        else:
            st.info("No required JD skills matched.")

    with right:
        st.write("### 🔴 Missing Skills")
        if result["Missing Skills"]:
            for skill in result["Missing Skills"]:
                st.write(f"❌ {display_skill(skill)}")
        else:
            st.success("All detected JD skills are present.")


def render_details(result):
    st.divider()
    st.subheader("📑 Resume Section Analysis")

    section_df = pd.DataFrame([
        {
            "Section": section,
            "Status": "✅ Present" if present else "❌ Missing",
        }
        for section, present in result["Sections"].items()
    ])

    st.dataframe(section_df, use_container_width=True, hide_index=True)

    st.subheader("🧠 Skill Gap Analysis")
    gap = round(100 - result["Skill Match"], 2)

    g1, g2 = st.columns(2)
    g1.metric("Skill Match", f"{result['Skill Match']:.2f}%")
    g2.metric("Skill Gap", f"{gap:.2f}%")

    if result["Missing Skills"]:
        st.warning(
            "Priority skill gaps: "
            + ", ".join(display_skill(x) for x in result["Missing Skills"][:10])
        )

    st.divider()
    st.subheader("🔑 Keyword Analysis")

    k1, k2 = st.columns(2)

    with k1:
        st.write("### ✅ Keywords Found")
        if result["Keyword Matched"]:
            for keyword in result["Keyword Matched"]:
                st.write(f"✅ {display_skill(keyword)}")
        else:
            st.info("No matching technical keywords detected.")

    with k2:
        st.write("### ❌ Keywords Missing")
        if result["Keyword Missing"]:
            for keyword in result["Keyword Missing"]:
                st.write(f"❌ {display_skill(keyword)}")
        else:
            st.success("No detected JD technical keywords are missing.")

    st.subheader("📌 Important JD Keywords")
    top_keywords = sorted(
        result["JD Keyword Counts"].items(),
        key=lambda x: (-x[1], display_skill(x[0]).lower()),
    )[:15]

    if top_keywords:
        keyword_df = pd.DataFrame([
            {
                "Keyword": display_skill(keyword),
                "Frequency": frequency,
            }
            for keyword, frequency in top_keywords
        ])
        st.dataframe(keyword_df, use_container_width=True, hide_index=True)
    else:
        st.info("No technical keywords detected in the JD.")

    st.divider()
    st.subheader("📈 Resume Evidence Analysis")

    e1, e2 = st.columns(2)
    e1.metric("Action-Oriented Terms", result["Action Count"])
    e2.metric("Metrics / Numbers", result["Metric Count"])

    st.divider()
    st.subheader("💡 Resume Improvement Suggestions")

    for suggestion in result["Suggestions"]:
        st.write(f"🔹 {suggestion}")

    st.subheader("🤖 AI/NLP Recommendations")

    for recommendation in result["Recommendations"]:
        st.write(f"💡 {recommendation}")


def render_report_download(result, key):
    report = build_report(result)

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        result["Candidate"].rsplit(".", 1)[0],
    )

    st.download_button(
        "📄 Download Candidate Report",
        data=report,
        file_name=f"{safe_name}_report.txt",
        mime="text/plain",
        key=key,
    )


def render_json_download(result, key):
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        result["Candidate"].rsplit(".", 1)[0],
    )

    export_data = {
        "candidate": result["Candidate"],
        "scores": {
            "match_score": result["Match Score"],
            "skill_match": result["Skill Match"],
            "keyword_match": result["Keyword Match"],
            "resume_quality": result["Resume Quality"],
            "overall_score": result["Overall Score"],
        },
        "matching_method": result["Match Method"],
        "status": result["Status"],
        "match_verdict": result["Match Verdict"],
        "quality_verdict": result["Quality Verdict"],
        "resume_skills": [display_skill(x) for x in result["Resume Skills"]],
        "jd_skills": [display_skill(x) for x in result["JD Skills"]],
        "matched_skills": [display_skill(x) for x in result["Matched Skills"]],
        "missing_skills": [display_skill(x) for x in result["Missing Skills"]],
        "sections": result["Sections"],
        "matched_keywords": [display_skill(x) for x in result["Keyword Matched"]],
        "missing_keywords": [display_skill(x) for x in result["Keyword Missing"]],
        "jd_keyword_counts": {
            display_skill(k): v
            for k, v in result["JD Keyword Counts"].items()
        },
        "action_count": result["Action Count"],
        "metric_count": result["Metric Count"],
        "suggestions": result["Suggestions"],
        "recommendations": result["Recommendations"],
    }

    st.download_button(
        "⬇️ Download JSON Report",
        data=json.dumps(export_data, indent=2, ensure_ascii=False),
        file_name=f"{safe_name}_report.json",
        mime="application/json",
        key=key,
    )


def clear_state(keys):
    for key in keys:
        st.session_state.pop(key, None)
    st.rerun()


# =========================================================
# HEADER
# =========================================================
st.title("🤖 AI Resume Screening Tool")
st.caption(
    "Interview-level resume screening using NLP, semantic matching, "
    "TF-IDF, skill gap analysis, ATS-style keyword analysis and candidate ranking."
)

# =========================================================
# SIDEBAR
# =========================================================
menu = st.sidebar.selectbox(
    "Choose Feature",
    [
        "Resume Match Score",
        "Skill Analysis",
        "Candidate Ranking",
        "About / How It Works",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("⚙️ Screening Model")

st.sidebar.write("Resume Match — **45%**")
st.sidebar.write("Skill Match — **30%**")
st.sidebar.write("Resume Quality — **15%**")
st.sidebar.write("Keyword Match — **10%**")

st.sidebar.caption(
    "Overall = Match×0.45 + Skill×0.30 + Quality×0.15 + Keyword×0.10"
)


# =========================================================
# 1. RESUME MATCH SCORE
# =========================================================
if menu == "Resume Match Score":
    st.header("📊 Resume Match Score + Resume Quality")

    jd = st.text_area(
        "Enter Job Description",
        height=240,
        key="match_jd",
        placeholder="Paste the complete job description here...",
    )

    resume_file = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"],
        key="match_resume_upload",
    )

    if st.button("🔍 Analyze Resume", type="primary", key="analyze_single"):
        if not jd.strip():
            st.warning("Please enter a Job Description.")
        elif not resume_file:
            st.warning("Please upload a resume PDF.")
        else:
            with st.spinner("Analyzing resume with NLP..."):
                result = analyze_candidate(resume_file, jd)

            if result is None:
                st.error(
                    "No readable text was found in this PDF. "
                    "Please upload a text-based PDF."
                )
            else:
                st.session_state["last_single_result"] = result

    result = st.session_state.get("last_single_result")

    if result:
        st.divider()
        st.subheader("📈 Resume Screening Dashboard")

        render_score_cards(result)
        render_score_breakdown(result)
        render_skill_section(result)
        render_details(result)

        st.divider()
        st.subheader("📥 Download Candidate Report")

        d1, d2, d3 = st.columns(3)

        with d1:
            render_report_download(result, "download_single_report")

        with d2:
            render_json_download(result, "download_single_json")

        with d3:
            if st.button("🗑️ Clear Analysis", key="clear_single_result"):
                clear_state(["last_single_result"])


# =========================================================
# 2. SKILL ANALYSIS
# =========================================================
elif menu == "Skill Analysis":
    st.header("🧠 Skill Analysis + Skill Gap")

    jd = st.text_area(
        "Enter Job Description",
        height=240,
        key="skill_jd",
        placeholder="Paste job description here...",
    )

    resume_file = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"],
        key="skill_resume_upload",
    )

    if st.button("🔍 Extract & Compare Skills", type="primary", key="skill_button"):
        if not jd.strip():
            st.warning("Please enter a Job Description.")
        elif not resume_file:
            st.warning("Please upload a resume PDF.")
        else:
            with st.spinner("Extracting and comparing skills..."):
                text = safe_extract_text(resume_file)

            if not text:
                st.error("No readable text found in the PDF.")
            else:
                resume_skills = extract_resume_skills(text)
                jd_skills = extract_resume_skills(jd)
                matched = [s for s in jd_skills if s in resume_skills]
                missing = [s for s in jd_skills if s not in resume_skills]

                percentage = round(
                    len(matched) / len(jd_skills) * 100
                    if jd_skills
                    else 0,
                    2,
                )

                st.session_state["skill_result"] = {
                    "resume_skills": resume_skills,
                    "jd_skills": jd_skills,
                    "matched": matched,
                    "missing": missing,
                    "percentage": percentage,
                }

    skill_result = st.session_state.get("skill_result")

    if skill_result:
        c1, c2, c3 = st.columns(3)
        c1.metric("Skills Found", len(skill_result["resume_skills"]))
        c2.metric("Matched Skills", len(skill_result["matched"]))
        c3.metric("Skill Match", f"{skill_result['percentage']:.2f}%")

        st.divider()

        a, b = st.columns(2)

        with a:
            st.subheader("📄 Skills Found in Resume")
            if skill_result["resume_skills"]:
                for skill in skill_result["resume_skills"]:
                    st.write(f"✅ {display_skill(skill)}")
            else:
                st.info("No skills detected.")

        with b:
            st.subheader("🎯 Skills Required by Job")
            if skill_result["jd_skills"]:
                for skill in skill_result["jd_skills"]:
                    st.write(f"🔹 {display_skill(skill)}")
            else:
                st.info("No technical skills detected in JD.")

        st.divider()

        a, b = st.columns(2)

        with a:
            st.subheader("🟢 Matched Skills")
            if skill_result["matched"]:
                for skill in skill_result["matched"]:
                    st.write(f"✅ {display_skill(skill)}")
            else:
                st.info("No matching skills found.")

        with b:
            st.subheader("🔴 Missing Skills")
            if skill_result["missing"]:
                for skill in skill_result["missing"]:
                    st.write(f"❌ {display_skill(skill)}")
            else:
                st.success("All detected required skills are present!")

        st.divider()

        if skill_result["missing"]:
            st.warning(
                "Skill Gap: "
                + ", ".join(display_skill(x) for x in skill_result["missing"])
            )


# =========================================================
# 3. CANDIDATE RANKING
# =========================================================
elif menu == "Candidate Ranking":
    st.header("🏆 Advanced Candidate Ranking")
    st.caption(
        "Multiple resumes are analyzed with the same transparent scoring model."
    )

    jd = st.text_area(
        "Enter Job Description",
        height=240,
        key="ranking_jd",
        placeholder="Paste the complete job description here...",
    )

    files = st.file_uploader(
        "Upload Multiple Candidate Resumes (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        key="ranking_upload",
    )

    if st.button("🏆 Analyze & Rank Candidates", type="primary", key="ranking_button"):
        if not jd.strip():
            st.warning("Please enter a Job Description.")
        elif not files:
            st.warning("Please upload at least one resume.")
        else:
            results = []

            with st.spinner("Analyzing all candidates..."):
                for uploaded in files:
                    result = analyze_candidate(uploaded, jd)
                    if result is not None:
                        results.append(result)

            results.sort(
                key=lambda x: x["Overall Score"],
                reverse=True,
            )

            st.session_state["ranking_results"] = results

    candidates = st.session_state.get("ranking_results", [])

    if candidates:
        st.success(f"{len(candidates)} candidate(s) analyzed successfully!")

        if st.button("🗑️ Clear Ranking Results", key="clear_ranking_results"):
            clear_state(["ranking_results"])

        best = candidates[0]

        st.divider()
        st.subheader("🏆 Highest Scoring Candidate")

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Candidate", best["Candidate"])
        b2.metric("Overall Score", f"{best['Overall Score']:.2f}%")
        b3.metric("Match Score", f"{best['Match Score']:.2f}%")
        b4.metric("Skill Match", f"{best['Skill Match']:.2f}%")

        st.caption(
            "The candidate shown above has the highest calculated score in this screening run. "
            "The score is not a final hiring decision."
        )

        st.divider()
        st.subheader("📊 Candidate Ranking")

        rows = []
        for rank, candidate in enumerate(candidates, start=1):
            rows.append({
                "Rank": rank,
                "Candidate": candidate["Candidate"],
                "Match Score (%)": candidate["Match Score"],
                "Skill Match (%)": candidate["Skill Match"],
                "Quality (%)": candidate["Resume Quality"],
                "Keyword Match (%)": candidate["Keyword Match"],
                "Overall Score (%)": candidate["Overall Score"],
                "Status": candidate["Status"],
            })

        ranking_df = pd.DataFrame(rows)

        st.dataframe(
            ranking_df,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("📈 Candidate Analytics Dashboard")

        total = len(candidates)
        average = round(
            sum(x["Overall Score"] for x in candidates) / total,
            2,
        )
        highly = sum(x["Overall Score"] >= 80 for x in candidates)
        recommended = sum(
            60 <= x["Overall Score"] < 80
            for x in candidates
        )
        not_recommended = sum(
            x["Overall Score"] < 60
            for x in candidates
        )

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Total Candidates", total)
        a2.metric("Average Score", f"{average}%")
        a3.metric("Highly Recommended", highly)
        a4.metric("Recommended", recommended)
        a5.metric("Needs Improvement", not_recommended)

        st.subheader("📊 Candidate Score Comparison")
        chart_df = ranking_df[["Candidate", "Overall Score (%)"]].copy()
        chart_df = chart_df.set_index("Candidate")
        st.bar_chart(chart_df)

        st.subheader("📌 Score Distribution")
        distribution = pd.DataFrame({
            "Category": [
                "Highly Recommended",
                "Recommended",
                "Needs Improvement",
            ],
            "Candidates": [
                highly,
                recommended,
                not_recommended,
            ],
        }).set_index("Category")
        st.bar_chart(distribution)

        st.divider()
        st.subheader("⚖️ Candidate Comparison")

        candidate_options = [
            f"{idx + 1}. {candidate['Candidate']}"
            for idx, candidate in enumerate(candidates)
        ]

        default_options = candidate_options[:min(2, len(candidate_options))]

        selected_names = st.multiselect(
            "Select up to 3 candidates",
            candidate_options,
            default=default_options,
            max_selections=3,
            key="candidate_comparison",
        )

        if selected_names:
            comparison_rows = []

            for option in selected_names:
                _, name = option.split(". ", 1)
                candidate = next(
                    x for x in candidates
                    if x["Candidate"] == name
                )

                comparison_rows.append({
                    "Candidate": candidate["Candidate"],
                    "Resume Match (%)": candidate["Match Score"],
                    "Skill Match (%)": candidate["Skill Match"],
                    "Quality (%)": candidate["Resume Quality"],
                    "Keyword Match (%)": candidate["Keyword Match"],
                    "Overall (%)": candidate["Overall Score"],
                    "Status": candidate["Status"],
                })

            st.dataframe(
                pd.DataFrame(comparison_rows),
                use_container_width=True,
                hide_index=True,
            )

        st.divider()
        st.subheader("🔎 Detailed Candidate Analysis")

        selected_name = st.selectbox(
            "Select a candidate",
            [x["Candidate"] for x in candidates],
            key="ranking_selected_candidate",
        )

        selected = next(
            x for x in candidates
            if x["Candidate"] == selected_name
        )

        render_score_cards(selected)
        render_score_breakdown(selected)
        render_skill_section(selected)
        render_details(selected)

        st.divider()
        st.subheader("📥 Downloads")

        d1, d2 = st.columns(2)

        with d1:
            render_report_download(
                selected,
                "download_ranking_report",
            )

        with d2:
            render_json_download(
                selected,
                "download_ranking_json",
            )

        csv_data = ranking_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Candidate Ranking CSV",
            data=csv_data,
            file_name="candidate_ranking.csv",
            mime="text/csv",
            key="download_ranking_csv",
        )

        st.divider()
        st.subheader("🧾 Screening Summary")

        st.write(
            f"**Candidates analyzed:** {total}  |  "
            f"**Average score:** {average}%  |  "
            f"**Highest calculated score:** {best['Overall Score']:.2f}%"
        )

        st.caption(
            "This is an AI-assisted screening tool. Final recruitment decisions "
            "should include human review and additional evaluation."
        )


# =========================================================
# 4. ABOUT
# =========================================================
else:
    st.header("ℹ️ How the AI Resume Screening Tool Works")

    st.markdown("""
### 🔄 Screening Pipeline

**1. PDF Text Extraction**  
The resume PDF is converted into readable text.

**2. Skill Extraction**  
Technical skills are detected from both the resume and the job description.

**3. NLP Resume–JD Matching**  
The app uses a hybrid approach:
- Semantic similarity when `sentence-transformers` is available
- TF-IDF lexical similarity
- Skill overlap

**4. Resume Quality Analysis**  
The tool checks contact details, education, experience, skills, projects,
achievements/certifications and resume length.

**5. ATS-Style Keyword Analysis**  
Important technical terms detected in the JD are compared with the resume.

**6. Skill Gap Analysis**  
The tool identifies matched and missing JD skills.

**7. Overall Candidate Score**

- Resume Match: 45%
- Skill Match: 30%
- Resume Quality: 15%
- Keyword Match: 10%

**8. Candidate Ranking**  
Multiple resumes can be analyzed and compared using the same scoring model.

**9. Reports**  
Candidate reports can be downloaded as TXT and JSON, and ranking data as CSV.

### 🧠 AI/ML Project Talking Point

The project combines **NLP, text similarity, semantic embeddings,
skill extraction, keyword analysis and rule-based scoring** to assist
resume screening.

The system is designed as an **AI-assisted decision-support tool**, not
as a replacement for human recruitment judgment.
""")

    st.info(
        "For the optional semantic model, install sentence-transformers. "
        "Without it, the application still works using TF-IDF + skill matching."
    )
