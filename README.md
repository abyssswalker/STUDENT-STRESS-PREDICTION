# Student Stress Check-in

A Streamlit app that uses a trained Random Forest classifier to estimate a
student stress level from 20 self-reported factors. The estimate is educational
and is not a diagnosis.

## Run locally

Use Python 3.14 and install the pinned dependencies:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The scikit-learn version is pinned to 1.9.0 to match the version that serialized
`student_stress_model.joblib`. Do not change that pin without retraining and
verifying the model artifact.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository. Include `streamlit_app.py`,
   `requirements.txt`, `student_stress_model.joblib`, and
   `StressLevelDataset.csv`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from that repository.
3. Select the deployment branch, set the app file to `streamlit_app.py`, and
   select Python 3.14 in the advanced settings.
4. Deploy and wait for dependency installation and app startup to complete.
5. Open the published URL and confirm that the check-in form and prediction
   display correctly.

The deployed app reads the model and CSV from the same directory as the Python
file. Keep the model artifact and CSV in the repository root unless you also
update the paths in `streamlit_app.py`. Anyone with access to the app can submit
answers; do not enter identifying or sensitive information.

## Model files

- `student_stress_model.joblib`: trained preprocessing pipeline, classifier,
  feature list, classes, and evaluation metrics.
- `StressLevelDataset.csv`: dataset used by the app to set input ranges.
- `train_random_forest.py`: script to retrain and regenerate the model.
- `Students Performance Dataset.csv`: additional project data; not used by the
  current model or app.

Retrain from the project directory with:

```powershell
python train_random_forest.py
```

Retraining replaces the model artifact. Re-check the evaluation metrics and
ensure its scikit-learn version matches the version deployed in `requirements.txt`.
