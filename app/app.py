import sys
import importlib
from pathlib import Path

import streamlit as st
import joblib
import re
import fitz
from scipy.sparse import hstack, csr_matrix

# Streamlit Cloud may execute this entrypoint with only app/ on sys.path.
# Resolve paths from this file so imports and model artifacts work from any cwd.
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
repository_root_string = str(REPOSITORY_ROOT)
if repository_root_string not in sys.path:
    sys.path.insert(0, repository_root_string)

import src.requirement_assessment as requirement_assessment

# Streamlit reruns app code in a long-lived process. If this helper was imported
# before a newly added function existed, reload it once to avoid a stale module.
if not hasattr(requirement_assessment, "extract_resume_experience"):
    requirement_assessment = importlib.reload(requirement_assessment)

assess_requirements = requirement_assessment.assess_requirements
extract_education_level = requirement_assessment.extract_education_level
extract_experience = requirement_assessment.extract_experience
extract_resume_experience = requirement_assessment.extract_resume_experience
extract_skills = requirement_assessment.extract_skills

BASE_DIR = REPOSITORY_ROOT

model = joblib.load(BASE_DIR / "models" / "enhanced_random_forest.pkl")
resume_vectorizer = joblib.load(BASE_DIR / "models" / "resume_vectorizer.pkl")
jd_vectorizer = joblib.load(BASE_DIR / "models" / "jd_vectorizer.pkl")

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

def extract_pdf_text(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""

    for page in doc:
        text += page.get_text() + "\n"

    doc.close()
    return text.strip()



def predict(resume, job_description):
    """Return the requirement-led result and the saved model result separately."""
    requirement_result = assess_requirements(resume, job_description)
    resume_clean = clean_text(resume)
    jd_clean = clean_text(job_description)

    resume_features = resume_vectorizer.transform([resume_clean])
    jd_features = jd_vectorizer.transform([jd_clean])

    # Structured features
    resume_skills = set(extract_skills(resume))
    jd_skills = set(extract_skills(job_description))

    skill_coverage = (
        len(resume_skills & jd_skills) / len(jd_skills) if jd_skills else 0
    )

    resume_exp = extract_resume_experience(resume)["years"]
    jd_exp = extract_experience(job_description)

    experience_match = (
        1 if jd_exp is None else int(resume_exp is not None and resume_exp >= jd_exp)
    )

    resume_edu = extract_education_level(resume)
    jd_edu = extract_education_level(job_description)

    education_match = (
        1 if jd_edu == 0
        else int(resume_edu > 0 and resume_edu >= jd_edu)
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

    ml_score = (
        class_probabilities.get("Suitable", 0) +
        0.5 * class_probabilities.get("Partially Suitable", 0)
    ) * 100

    return {
        "score": requirement_result["score"],
        "suitability": requirement_result["suitability"],
        "requirements": requirement_result,
        "ml_prediction": str(prediction),
        "ml_score": round(float(ml_score), 2),
        "ml_probabilities": {
            k: round(float(v) * 100, 2)
            for k, v in class_probabilities.items()
        }
    }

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
            st.metric("Requirement Match Score", f"{result['score']} / 100")

        with col2:
            st.metric("Final Suitability", result["suitability"])

        requirements = result["requirements"]

        st.divider()
        st.subheader("Requirement Assessment")
        st.caption(
            "The final label is based on extracted JD requirements. "
            "Required skills count fully; preferred skills count half. "
            "Unidentified candidate experience or education is shown as unknown."
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Matched skills**")
            if requirements["matched_skills"]:
                st.success(", ".join(requirements["matched_skills"]))
            else:
                st.write("No matching skills found.")
            st.markdown("**Missing required skills**")
            if requirements["missing_required_skills"]:
                st.warning(", ".join(requirements["missing_required_skills"]))
            else:
                st.success("No recognized required skills are missing.")

        with col2:
            st.markdown("**Missing preferred skills**")
            if requirements["missing_preferred_skills"]:
                st.info(", ".join(requirements["missing_preferred_skills"]))
            else:
                st.write("No recognized preferred skills are missing.")
            st.markdown("**Detected JD skill requirements**")
            st.write(
                f"{len(requirements['required_skills'])} required · "
                f"{len(requirements['preferred_skills'])} preferred"
            )
            if requirements["mandatory_missing_skills"]:
                st.warning(
                    "Explicitly mandatory skills missing: "
                    + ", ".join(requirements["mandatory_missing_skills"])
                )

        st.divider()
        st.subheader("Experience Assessment")
        exp = requirements["experience"]
        if exp["months"] is not None:
            duration_prefix = "Approximately " if exp["source"] == "employment dates" or exp["approximate"] else ""
            duration_text = f"{duration_prefix}{exp['months']} months of work experience"
            if exp["internship_months"] is not None:
                duration_text += (
                    f" ({exp['internship_months']} months internship; "
                    f"{exp['full_time_months']} months explicitly full-time; "
                    f"{exp['other_work_months']} months work type unspecified)"
                )
            st.write(duration_text + ("; currently ongoing." if exp["ongoing"] else "."))
        else:
            st.write("Resume work experience: unknown (no reliable duration detected).")
        if exp["required_years"] is None:
            st.info("No experience requirement detected in the JD.")
        elif exp["resume_years"] is None:
            st.warning(f"Resume experience not detected; JD asks for {exp['required_years']} years.")
        elif exp["status"] == "meets":
            st.success(
                f"Meets experience requirement ({exp['months']} months / "
                f"{exp['required_years']} years required)."
            )
        else:
            st.warning(
                f"Does not meet the {exp['required_years']}-year requirement "
                f"({exp['months']} months detected)."
            )

        edu = requirements["education"]

        st.divider()
        st.subheader("Education / Qualification Assessment")

        education_names = {
            0: "Not specified / Not detected",
            1: "Bachelor's degree",
            2: "Master's degree",
            3: "PhD / Doctorate"
        }

        st.write(f"**Resume qualification:** {education_names[edu['resume_level']]}")
        st.write(f"**Required qualification:** {education_names[edu['required_level']]}")
        if edu["required_level"] == 0:
            st.info("No specific education requirement detected.")
        elif edu["resume_level"] == 0:
            st.warning("Could not identify a qualification in the resume.")
        elif edu["status"] == "meets":
            st.success("Meets the detected education requirement.")
        else:
            st.warning("Does not meet the detected education requirement.")

        st.progress(result["score"] / 100)

        st.divider()
        st.subheader("Random Forest Prediction (supporting analysis)")
        st.metric("ML prediction", result["ml_prediction"])
        st.caption(f"The model's separate probability-derived score is {result['ml_score']} / 100.")
        if result["ml_prediction"] != result["suitability"]:
            st.info("The ML prediction differs from the requirement-based final suitability shown above.")

        st.subheader("Random Forest class probabilities")
        st.json(result["ml_probabilities"])
