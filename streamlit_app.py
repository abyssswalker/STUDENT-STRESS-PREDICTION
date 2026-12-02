"""Streamlit interface for the student stress-level classifier."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "student_stress_model.joblib"
DATA_PATH = PROJECT_DIR / "StressLevelDataset.csv"

FEATURE_GROUPS = {
    "Wellbeing": [
        "anxiety_level",
        "self_esteem",
        "mental_health_history",
        "depression",
        "headache",
        "blood_pressure",
        "sleep_quality",
        "breathing_problem",
    ],
    "Study & campus": [
        "academic_performance",
        "study_load",
        "teacher_student_relationship",
        "future_career_concerns",
        "noise_level",
        "living_conditions",
        "safety",
        "basic_needs",
    ],
    "Social life": [
        "social_support",
        "peer_pressure",
        "extracurricular_activities",
        "bullying",
    ],
}

STRESS_LABELS = {
    0: ("Low", "Your answers are most consistent with a lower stress level."),
    1: ("Moderate", "Your answers are most consistent with a moderate stress level."),
    2: ("High", "Your answers are most consistent with a higher stress level."),
}


@st.cache_resource
def load_model(path: str, modified_time: float) -> dict:
    del modified_time
    return joblib.load(path)


@st.cache_data
def load_dataset(path: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    return pd.read_csv(path)


def display_label(feature: str) -> str:
    return feature.replace("_", " ").capitalize()


def main() -> None:
    st.set_page_config(
        page_title="Student Stress Check-in",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root { color-scheme: light; }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: #f5f8f6;
            color: #173b33;
            --text-color: #173b33;
            --background-color: #f5f8f6;
            --secondary-background-color: #ffffff;
            --primary-color: #267b68;
        }
        section[data-testid="stSidebar"] {
            background: #e9f2ed;
            color: #173b33;
            --text-color: #173b33;
            --background-color: #e9f2ed;
            --secondary-background-color: #ffffff;
            --primary-color: #267b68;
        }
        [data-testid="stHeader"] { background: rgba(245, 248, 246, 0.9); }
        .hero {
            padding: 2rem 2.2rem;
            border-radius: 20px;
            color: white;
            background: linear-gradient(120deg, #123f3a, #267b68);
            margin-bottom: 1.4rem;
        }
        .hero, .hero * { color: #ffffff; }
        .hero h1 { margin: 0 0 .45rem 0; font-size: 2.25rem; }
        .hero p { margin: 0; font-size: 1.05rem; opacity: .9; }
        div[data-testid="stForm"] {
            background: white;
            border: 1px solid #e1e9e4;
            border-radius: 16px;
            padding: 1.25rem;
        }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid #e1e9e4;
            padding: 1rem;
            border-radius: 12px;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
            color: #173b33 !important;
        }
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * {
            color: #173b33 !important;
        }
        [data-baseweb="select"] > div {
            background: #ffffff;
            border-color: #cddbd2;
            color: #173b33;
        }
        [data-testid="stFormSubmitButton"] button {
            background: #267b68;
            border-color: #267b68;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h1>A mindful student check-in</h1>
            <p>Reflect on a few parts of student life and get an estimate from the
            trained stress-level model.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.is_file():
        st.error(f"Model file not found: {MODEL_PATH.name}")
        st.stop()
    if not DATA_PATH.is_file():
        st.error(f"Training dataset not found: {DATA_PATH.name}")
        st.stop()

    artifact = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    data = load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    features = artifact.get("features", [])
    missing_features = [feature for feature in features if feature not in data.columns]
    if missing_features:
        st.error(
            "The dataset does not contain all model features: "
            + ", ".join(missing_features)
        )
        st.stop()

    metrics = artifact.get("metrics", {})
    with st.sidebar:
        st.subheader("About this model")
        if "accuracy" in metrics:
            st.metric("Held-out accuracy", f"{metrics['accuracy']:.1%}")
        if "macro_f1" in metrics:
            st.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        st.caption(
            f"Evaluation used {metrics.get('train_rows', '—')} training rows and "
            f"{metrics.get('test_rows', '—')} held-out rows."
        )
        st.divider()
        st.caption(
            "Model estimates are educational and are not a diagnosis or a substitute "
            "for support from a qualified professional."
        )

    st.write(
        "Move each slider to the answer that feels closest. "
        "Your responses are used only to calculate this estimate."
    )
    grouped_features = {
        group: [feature for feature in group_features if feature in features]
        for group, group_features in FEATURE_GROUPS.items()
    }
    ungrouped_features = [
        feature
        for feature in features
        if not any(feature in group_features for group_features in grouped_features.values())
    ]
    if ungrouped_features:
        grouped_features["Other factors"] = ungrouped_features

    values = {}
    with st.form("stress_checkin"):
        columns = st.columns(2)
        for index, (group, group_features) in enumerate(grouped_features.items()):
            with columns[index % 2]:
                st.subheader(group)
                for feature in group_features:
                    series = pd.to_numeric(data[feature], errors="coerce").dropna()
                    if series.empty:
                        st.error(f"No valid training values found for {feature}.")
                        st.stop()
                    minimum = int(series.min())
                    maximum = int(series.max())
                    mode = series.mode()
                    default = int(mode.iloc[0]) if not mode.empty else minimum
                    if minimum == 0 and maximum == 1:
                        choice = st.selectbox(
                            display_label(feature),
                            options=[0, 1],
                            index=default,
                            format_func=lambda value: "Yes" if value else "No",
                            key=feature,
                        )
                        values[feature] = choice
                    else:
                        values[feature] = st.slider(
                            display_label(feature),
                            min_value=minimum,
                            max_value=maximum,
                            value=max(minimum, min(default, maximum)),
                            step=1,
                            key=feature,
                        )

        submitted = st.form_submit_button(
            "Get my estimate",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_data = pd.DataFrame([[values[feature] for feature in features]], columns=features)
        prediction = int(artifact["model"].predict(input_data)[0])
        probabilities = artifact["model"].predict_proba(input_data)[0]
        classes = [int(value) for value in artifact["classes"]]
        confidence = float(max(probabilities))
        label, description = STRESS_LABELS.get(
            prediction, (f"Level {prediction}", "The model returned an estimated level.")
        )

        st.divider()
        st.subheader("Your estimate")
        result_col, confidence_col = st.columns([2, 1])
        with result_col:
            st.success(f"**{label} stress estimate**  \n{description}")
        with confidence_col:
            st.metric("Model confidence", f"{confidence:.0%}")
        with st.expander("See how the model weighed its possible levels"):
            for class_value, probability in zip(classes, probabilities):
                class_label = STRESS_LABELS.get(
                    class_value, (f"Level {class_value}", "")
                )[0]
                st.progress(
                    float(probability),
                    text=f"{class_label}: {probability:.0%}",
                )
        st.info(
            "This is a pattern-based estimate, not a clinical assessment. "
            "If stress is affecting your wellbeing, consider reaching out to someone "
            "you trust or a qualified support professional."
        )


if __name__ == "__main__":
    main()
