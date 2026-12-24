# AI Resume Screening Tool

## Project Overview
The AI Resume Screening Tool is a Python-based application that analyzes resumes and compares them with job descriptions to estimate candidate suitability.

## Technologies Used
- Python
- streamlit
- pdf plumber
- TF-IDF
- Cosine Similarity

## Key Features
- Upload PDF resumes.
- Extract text from resumes using pdf plumber.
- Compare resumes with job descriptions.
- Calculate resume matching scores.
- Display results through a streamlit interface.

## How It Works
1. User uploads a PDF resume.
2. The application extracts resume text.
3. User provides a job description.
4. TF-IDF converts text into numerical vectors.
5. Cosine Similarity calculates the matching score.
6. The application displays the result.

## Installation and Setup

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Type
Individual Project

## Developed By
Devyani Pandey
