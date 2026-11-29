# Resume–Job Description Suitability Prediction System

## 1. Project Overview

This project is an ML-based system that evaluates how well a candidate's resume matches a given job description.

It accepts resume text or a PDF resume and a job description, then predicts the candidate's suitability.

The system provides:
- Matching score (0–100)
- Suitability classification: Suitable, Partially Suitable, or Unsuitable
- Matched and missing skills
- Experience and education requirement assessment
- Prediction probabilities and explanatory information

## 2. Technology Stack

- **Programming:** Python
- **ML:** Scikit-learn, Random Forest
- **NLP:** TF-IDF, text preprocessing
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **PDF Extraction:** PyMuPDF
- **Model Persistence:** Joblib / Pickle

## 3. Dataset

Dataset: [Resume Job Fit Merged Dataset](https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1)

The dataset contains resume and job description pairs with suitability labels.

Original labels were mapped as follows:

| Original Label | Project Label |
|---|---|
| Good Fit | Suitable |
| Potential Fit | Partially Suitable |
| No Fit | Unsuitable |

The dataset contains approximately 80,017 training records and 13,716 test records.

**Note:** Large raw dataset files and the generated validation pickle are excluded from this Git repository because of their size. Download the original dataset from Hugging Face to reproduce the dataset experiments.

## 4. Machine Learning Approach

### Text Preprocessing
- Converted text to lowercase
- Handled inconsistent spacing and formatting
- Cleaned punctuation while preserving useful technical terms
- Processed resume and job description text separately

### Feature Engineering
- Separate TF-IDF vectorizers for resumes and job descriptions
- Unigram and bigram features
- Skill coverage
- Experience requirement match
- Education requirement match

### Model Comparison

Multiple models were evaluated using a resume-grouped validation split.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 71.44% | 59.78% |
| Random Forest | 85.12% | 73.62% |
| XGBoost | 81.98% | 70.61% |
| MLP | 85.56% | 69.96% |
| Enhanced Random Forest | **86.11%** | **74.94%** |

The Enhanced Random Forest was selected based on its macro F1 performance, which gives better consideration to the imbalanced suitability classes.

### Final Model

The final model uses:
- RandomForestClassifier
- 100 estimators
- Maximum depth: 30
- Minimum samples per leaf: 2
- Balanced class weights

The saved model and TF-IDF vectorizers are available in the `models/` directory.

## 5. Evaluation

Final resume-grouped validation results:

- Accuracy: **86.11%**
- Macro F1-score: **74.94%**

The model performs better on the majority Unsuitable class than on the smaller suitability classes. This highlights the importance of evaluating class-wise performance rather than relying on accuracy alone.

## 6. Project Structure

```text
CampusPe_MLassignement/
├── app/
│   └── app.py
├── dataset/
│   ├── raw/
│   └── error_analysis_samples.csv
├── models/
│   ├── random_forest.pkl
│   ├── enhanced_random_forest.pkl
│   ├── resume_vectorizer.pkl
│   └── jd_vectorizer.pkl
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   └── 02_prediction_system.ipynb
├── src/
│   ├── __init__.py
│   └── requirement_assessment.py
├── .gitignore
├── requirements.txt
├── requirements-notebooks.txt
└── README.md
```

## 7. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YaassinMD/Campuspe_Assignment.git
cd Campuspe_Assignment
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The root `requirements.txt` contains only the Streamlit app's runtime dependencies.
To run the analysis notebooks as well, install their additional dependencies:

```bash
pip install -r requirements-notebooks.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal.

## 8. Limitations and Critical Analysis

- The dataset uses generated suitability labels, which may not fully represent real recruiter decisions.
- The dataset has class imbalance, affecting performance on minority classes.
- TF-IDF relies on vocabulary overlap and may struggle with unfamiliar skills, synonyms, and emerging job domains.
- The rule-based skill extractor uses a predefined skill list and may miss skills not included in it.
- Missing resume information can affect experience and education assessments.
- The model should support, not replace, human recruitment decisions.

A warning is provided when the ML prediction differs from the rule-based assessment, encouraging human review.

## 9. Future Improvements

- Expand skill extraction using semantic NLP models.
- Improve handling of missing and unknown candidate information.
- Evaluate on real recruiter-labelled data.
- Improve generalization to unseen candidates and job domains.
- Add explainability techniques to help users understand predictions.

---

**Disclaimer:** This project is an experimental decision-support system. Its predictions should not be treated as definitive hiring decisions.
