import streamlit as st
import joblib
import re
import fitz

from scipy.sparse import hstack,csr_matrix

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "enhanced_random_forest.pkl"))
resume_vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "resume_vectorizer.pkl"))
jd_vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "jd_vectorizer.pkl"))

def clean_text(text):
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
    text = re.sub(r'(?<=[0-9])(?=[A-Z])', ' ', text)
    text = text.lower()

    headings = [
        "summary", "highlights", "experience",
        "work experience", "education", "skills",
        "technical skills", "projects", "certifications"
    ]

    for heading in headings:
        pattern = rf"\b({re.escape(heading)})(?=[a-z])"
        text = re.sub(pattern, r"\1 ", text, flags=re.IGNORECASE)

    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s+#./-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def extract_education_level(text):
    text = text.lower()

    if re.search(r'\b(phd|ph\.d|doctorate|doctoral)\b', text):
        return 3

    if re.search(r'\b(m\.?tech|master|mba|mca|msc|m\.?sc)\b', text):
        return 2

    if re.search(r'\b(b\.?tech|b\.?e|bachelor|bsc|bca)\b', text):
        return 1

    return 0

def extract_pdf_text(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""

    for page in doc:
        text += page.get_text() + "\n"

    doc.close()
    return text.strip()



def predict(resume, job_description):

    resume_clean = clean_text(resume)
    jd_clean = clean_text(job_description)

    resume_features = resume_vectorizer.transform([resume_clean])
    jd_features = jd_vectorizer.transform([jd_clean])

    # Structured features
    resume_skills = set(extract_skills(resume))
    jd_skills = set(extract_skills(job_description))

    skill_coverage = (
        len(resume_skills & jd_skills) / len(jd_skills)
        if jd_skills else 0
    )

    resume_exp = extract_experience(resume)
    jd_exp = extract_experience(job_description)

    experience_match = (
        1 if jd_exp is None
        else int(resume_exp is not None and resume_exp >= jd_exp)
    )

    resume_edu = extract_education_level(resume)
    jd_edu = extract_education_level(job_description)

    education_match = (
        1 if jd_edu == 0
        else int(resume_edu >= jd_edu)
    )

    structured_features = csr_matrix([[
        skill_coverage,
        experience_match,
        education_match
    ]])

    # Combine all features
    X = hstack([
        resume_features,
        jd_features,
        structured_features
    ]).tocsr()

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    class_probabilities = dict(zip(model.classes_, probabilities))

    score = (
        class_probabilities.get("Suitable", 0) +
        0.5 * class_probabilities.get("Partially Suitable", 0)
    ) * 100

    return {
        "score": round(float(score), 2),
        "prediction": prediction,
        "probabilities": {
            k: round(float(v) * 100, 2)
            for k, v in class_probabilities.items()
        }
    }

skills_list = [
    "python", "java", "c++", "c#", "javascript",
    "sql", "html", "css", "react", "node.js",
    "machine learning", "deep learning",
    "natural language processing", "nlp",
    "tensorflow", "pytorch", "scikit-learn",
    "pandas", "numpy", "flask", "fastapi",
    "aws", "azure", "docker", "kubernetes",
    "git", "linux", "mongodb", "mysql",
    "postgresql", "power bi", "tableau", "excel"
]


def extract_skills(text):
    found = []

    for skill in skills_list:
        pattern = r'(?<!\w)' + re.escape(skill) + r'(?!\w)'

        if re.search(pattern, text.lower()):
            found.append(skill)

    return found


def extract_experience(text):

    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+(?:professional\s+)?experience',
        r'(\d+)\+?\s*years?\s+experience',
        r'minimum\s+of\s+(\d+)\+?\s*years?',
        r'minimum\s+(\d+)\+?\s*years?',
        r'at\s+least\s+(\d+)\+?\s*years?'
    ]

    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return int(match.group(1))

    return None

st.set_page_config(
    page_title="Resume Suitability Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Resume Suitability Analyzer")
st.write("AI/ML-powered resume and job description matching system.")

st.subheader("Upload Resume")

uploaded_file = st.file_uploader(
    "Upload your resume PDF",
    type=["pdf"]
)

resume_text = ""

if uploaded_file:
    resume_text = extract_pdf_text(uploaded_file)
    st.success("Resume extracted successfully!")

st.subheader("Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=200
)

if st.button("Analyze Resume", type="primary"):

    if not resume_text:
        st.warning("Please upload a resume PDF.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        result = predict(resume_text, job_description)

        st.divider()
        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("ML Suitability Score", f"{result['score']} / 100")

        with col2:
            st.metric("Suitability", result["prediction"])

        
        # Skill Analysis
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(job_description)

        matched_skills = sorted(set(resume_skills) & set(jd_skills))
        missing_skills = sorted(set(jd_skills) - set(resume_skills))

        st.divider()
        st.subheader("Skill Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Matched Skills**")
            if matched_skills:
                st.success(", ".join(matched_skills))
            else:
                st.write("No matching skills found.")

        with col2:
            st.markdown("**Missing Skills**")
            if missing_skills:
                st.warning(", ".join(missing_skills))
            else:
                st.success("No missing skills detected.")

        # Experience Assessment
        resume_exp = extract_experience(resume_text)
        jd_exp = extract_experience(job_description)

        st.divider()
        st.subheader("Experience Assessment")

        if resume_exp is not None and jd_exp is not None:
            if resume_exp >= jd_exp:
                st.success(
                    f"Meets experience requirement "
                    f"({resume_exp} years / {jd_exp} years required)."
                )
            else:
                st.warning(
                    f"Does not meet experience requirement "
                    f"({resume_exp} years / {jd_exp} years required)."
                )
        elif jd_exp is not None:
            st.warning("Could not identify experience in the resume.")
        else:
            st.info("No specific experience requirement detected.")
        # Education / Qualification Assessment
        resume_edu = extract_education_level(resume_text)
        jd_edu = extract_education_level(job_description)

        st.divider()
        st.subheader("Education / Qualification Assessment")

        education_names = {
            0: "Not specified / Not detected",
            1: "Bachelor's degree",
            2: "Master's degree",
            3: "PhD / Doctorate"
        }

        st.write(f"**Resume qualification:** {education_names[resume_edu]}")
        st.write(f"**Required qualification:** {education_names[jd_edu]}")

        if jd_edu == 0:
            st.info("No specific education requirement detected.")
        elif resume_edu == 0:
            st.warning("Could not identify a qualification in the resume.")
        elif resume_edu >= jd_edu:
            st.success("Meets the detected education requirement.")
        else:
            st.warning("Does not meet the detected education requirement.")
        # Overall Requirement Summary
        st.divider()
        st.subheader("Overall Requirement Summary")

        total_skills = len(jd_skills)
        matched_count = len(matched_skills)

        skill_match_percentage = (
            (matched_count / total_skills) * 100
            if total_skills > 0 else 0
        )

        st.metric("Skill Coverage", f"{skill_match_percentage:.1f}%")
        st.progress(skill_match_percentage / 100)

        experience_match = (
            jd_exp is None
            or (resume_exp is not None and resume_exp >= jd_exp)
        )

        if skill_match_percentage >= 80 and experience_match and (
            jd_edu == 0 or (resume_edu > 0 and resume_edu >= jd_edu)
        ):
            st.success("Strong alignment with detected skill, experience, and education requirements.")
        else:
            st.warning("Some detected requirements may need further review.")

        if (
            result["prediction"] == "Unsuitable"
            and skill_match_percentage >= 80
            and experience_match
        ):
            st.warning(
                "The ML prediction differs from the rule-based assessment. "
                "Human review is recommended."
            )

        st.info(
            "The ML prediction is generated independently from the rule-based "
            "skill and experience checks. Skill coverage is not the same as "
            "overall job suitability."
        )

        # Class Probabilities
        st.divider()
        st.subheader("Class Probabilities")
        st.json(result["probabilities"])
