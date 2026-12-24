import re
import math
from collections import Counter


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):
    """
    Clean resume/JD text.
    """
    if not text:
        return ""

    text = str(text).lower()

    # Keep letters, numbers and common skill symbols
    text = re.sub(r"[^a-zA-Z0-9+#.\- ]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================================
# STOP WORDS
# =========================================================

STOP_WORDS = {
    "the", "and", "for", "with", "from",
    "this", "that", "have", "has", "are",
    "was", "were", "will", "you", "your",
    "our", "their", "they", "into", "about",
    "using", "used", "use", "job", "role",
    "work", "working", "candidate", "skills",
    "a", "an", "in", "on", "of", "to",
    "is", "be", "as", "at", "or", "by"
}


# =========================================================
# KEYWORD EXTRACTION
# =========================================================

def get_keywords(text):
    """
    Extract useful keywords from text.
    """
    text = clean_text(text)

    words = re.findall(
        r"[a-zA-Z0-9+#.\-]+",
        text
    )

    keywords = []

    for word in words:
        if len(word) > 2 and word not in STOP_WORDS:
            keywords.append(word)

    return keywords


# =========================================================
# KEYWORD MATCH SCORE
# =========================================================

def keyword_match_score(resume_text, jd_text):
    """
    Calculate percentage of JD keywords
    found in the resume.
    """

    resume_words = set(
        get_keywords(resume_text)
    )

    jd_words = set(
        get_keywords(jd_text)
    )

    if not jd_words:
        return 0.0

    matched = resume_words.intersection(jd_words)

    score = (
        len(matched) / len(jd_words)
    ) * 100

    return round(score, 2)


# =========================================================
# COSINE SIMILARITY
# =========================================================

def cosine_similarity_text(text1, text2):
    """
    Calculate cosine similarity using
    pure Python.

    No sklearn required.
    """

    words1 = get_keywords(text1)
    words2 = get_keywords(text2)

    if not words1 or not words2:
        return 0.0

    counter1 = Counter(words1)
    counter2 = Counter(words2)

    all_words = set(
        counter1.keys()
    ).union(
        counter2.keys()
    )

    dot_product = 0
    magnitude1 = 0
    magnitude2 = 0

    for word in all_words:

        value1 = counter1.get(word, 0)
        value2 = counter2.get(word, 0)

        dot_product += value1 * value2

        magnitude1 += value1 ** 2
        magnitude2 += value2 ** 2

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    similarity = dot_product / (
        math.sqrt(magnitude1)
        * math.sqrt(magnitude2)
    )

    return round(similarity * 100, 2)


# =========================================================
# FINAL MATCH SCORE
# =========================================================

def get_match_score(resume_text, jd_text):
    """
    Main matching function.

    Uses:
        70% Keyword Matching
        30% Cosine Similarity

    Does NOT require:
        torch
        sentence-transformers
        sklearn
    """

    resume_text = clean_text(resume_text)
    jd_text = clean_text(jd_text)

    if not resume_text or not jd_text:
        return 0.0, "No text"

    # Keyword score
    keyword_score = keyword_match_score(
        resume_text,
        jd_text
    )

    # Cosine similarity
    cosine_score = cosine_similarity_text(
        resume_text,
        jd_text
    )

    # Final score
    final_score = (
        keyword_score * 0.70
        + cosine_score * 0.30
    )

    final_score = max(
        0,
        min(final_score, 100)
    )

    return round(
        final_score,
        2
    ), "Keyword + Cosine Matching"


# =========================================================
# OLD FUNCTION SUPPORT
# =========================================================

def calculate_match_score(resume_text, jd_text):
    """
    Compatibility function for existing app.py.
    """

    score, method = get_match_score(
        resume_text,
        jd_text
    )

    return score

