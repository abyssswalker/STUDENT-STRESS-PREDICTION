# Student Stress Check-in — Project Report

**Project type:** Student stress-level classification and interactive web app  
**Model:** Random Forest classifier with preprocessing pipeline  
**App:** Streamlit (`streamlit_app.py`)  
**Report date:** December 2, 2026

## 1. Project overview

The project estimates a student stress class from 20 factors covering wellbeing,
academic/campus conditions, and social life. Users can adjust the input controls
in a browser form and receive a class estimate and the model's probabilities
for its three classes.

The result is a pattern-based estimate for educational use only. It is not a
clinical assessment or diagnosis and should not replace qualified support.

## 2. Data and inputs

The model was trained using `StressLevelDataset.csv`, which contains 1,100 rows,
20 predictor columns, and the `stress_level` target. The target has three
classes: 0, 1, and 2. The dataset is approximately balanced:

| Class | Rows |
|---:|---:|
| 0 | 373 |
| 1 | 358 |
| 2 | 369 |

The frontend groups the predictors into wellbeing, study/campus, and social
life. Its numeric ranges are derived from the training CSV. Binary columns are
presented as Yes/No choices. `Students Performance Dataset.csv` is included in
the project folder but is not used by the current training script or app.

## 3. Model and evaluation

The saved artifact contains a scikit-learn pipeline with imputation,
categorical encoding support, and a 300-tree `RandomForestClassifier`.
The training script uses a stratified 80/20 split with a fixed random seed,
records the hold-out metrics, and then refits the deployable pipeline on all
labeled rows.

| Metric | Saved result |
|---|---:|
| Training rows | 880 |
| Held-out rows | 220 |
| Accuracy | 88.64% |
| Macro F1 | 0.886 |
| Mean absolute error | 0.168 |

These are the metrics stored in `student_stress_model.joblib`; they describe one
random hold-out split from the supplied dataset. They are not a guarantee of
performance on new schools or future students. The current report does not
include external validation, subgroup fairness analysis, calibration testing,
or a clinical review.

## 4. Application and deployment

The Streamlit app loads the saved model and the training CSV from the project
directory, validates that the expected features are present, accepts all 20
inputs, and displays the predicted class and class probabilities. It does not
write submitted form values to a project data file.

Deployment instructions for Streamlit Community Cloud are in `README.md`.
`requirements.txt` pins the dependencies used for verification. In particular,
scikit-learn is pinned to **1.9.0**, which is the version that serialized the
model artifact; using another scikit-learn version can cause compatibility
warnings or failures. The selected deployment Python runtime should be Python
3.14.

## 5. Verification performed

- Loaded the existing joblib artifact and confirmed its target, 20 features,
  three classes, and stored metrics.
- Confirmed the feature columns correspond to the stress dataset.
- Ran a sample dataset row through the saved pipeline and obtained a prediction
  and class probabilities.
- Compiled the Streamlit app and ran a Streamlit app smoke test: all 20 input
  controls rendered and submitting the form displayed a prediction.

## 6. Limitations and responsible use

- Self-reported inputs and the supplied dataset may not represent every student
  population or situation.
- A single random train/test split does not establish generalization, causality,
  or clinical validity.
- The displayed confidence is the classifier's probability output, not a
  measure of medical certainty.
- Avoid collecting names, contact details, or other identifying information.
  Keep the hosted app's access settings appropriate for the intended audience.
- Obtain appropriate review, consent, privacy safeguards, and domain expertise
  before using this tool in real student-support decisions.

## 7. Project files

- `streamlit_app.py` — interactive frontend and inference.
- `train_random_forest.py` — model training and evaluation workflow.
- `student_stress_model.joblib` — trained deployable model artifact.
- `StressLevelDataset.csv` — stress dataset and UI range source.
- `Students Performance Dataset.csv` — additional dataset, not currently used.
- `requirements.txt` — pinned runtime dependencies.
- `.streamlit/config.toml` — light theme and Streamlit settings.
