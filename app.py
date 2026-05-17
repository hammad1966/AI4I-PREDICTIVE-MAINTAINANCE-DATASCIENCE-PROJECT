import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
ENCODER_PATH = BASE_DIR / "encoder.pkl"

NUMERICAL_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

REQUIRED_INPUT_COLS = ["Type"] + NUMERICAL_COLS

MACHINE_TYPE_LABELS = {
    "L": "L - Low quality variant",
    "M": "M - Medium quality variant",
    "H": "H - High quality variant",
}


@st.cache_resource
def load_artifacts(artifact_signature):
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    with open(SCALER_PATH, "rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    with open(ENCODER_PATH, "rb") as encoder_file:
        encoder = pickle.load(encoder_file)

    return model, scaler, encoder


def get_artifact_signature():
    return (
        MODEL_PATH.stat().st_mtime,
        SCALER_PATH.stat().st_mtime,
        ENCODER_PATH.stat().st_mtime,
    )


def build_input_frame(
    machine_type,
    air_temp,
    process_temp,
    rotational_speed,
    torque,
    tool_wear,
):
    return pd.DataFrame(
        [
            {
                "Type": machine_type,
                "Air temperature [K]": air_temp,
                "Process temperature [K]": process_temp,
                "Rotational speed [rpm]": rotational_speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear,
            }
        ]
    )


def preprocess_input(input_df, model, scaler, encoder):
    processed_df = input_df.copy()
    processed_df["Type"] = processed_df["Type"].astype(str).str.upper().str.strip()
    processed_df["Type"] = encoder.transform(processed_df["Type"])
    processed_df[NUMERICAL_COLS] = scaler.transform(processed_df[NUMERICAL_COLS])

    if hasattr(model, "feature_names_in_"):
        processed_df = processed_df[list(model.feature_names_in_)]

    return processed_df


def predict_with_probability(input_df, model, scaler, encoder):
    model_input = preprocess_input(input_df, model, scaler, encoder)
    predictions = model.predict(model_input)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[:, 1]
    else:
        probabilities = predictions.astype(float)

    return predictions, probabilities


def get_risk_level(failure_probability):
    if failure_probability >= 0.70:
        return "Critical", "Stop-and-inspect recommended before continuing."
    if failure_probability >= 0.40:
        return "High", "Schedule maintenance as soon as possible."
    if failure_probability >= 0.20:
        return "Medium", "Monitor closely and plan a preventive check."
    return "Low", "Continue normal operation with routine monitoring."


def get_risk_label(failure_probability):
    return get_risk_level(failure_probability)[0]


def build_maintenance_suggestions(input_df, failure_probability):
    row = input_df.iloc[0]
    suggestions = []

    if failure_probability >= 0.70:
        suggestions.append(
            "Pause operation and inspect the machine before running another cycle."
        )
    elif failure_probability >= 0.40:
        suggestions.append(
            "Run a maintenance check during the next available production break."
        )
    elif failure_probability >= 0.20:
        suggestions.append(
            "Keep this machine on a watch list and compare the next few readings."
        )
    else:
        suggestions.append("No urgent maintenance is suggested by the model right now.")

    if row["Tool wear [min]"] >= 200:
        suggestions.append("Tool wear is high, so inspect or replace the cutting tool.")
    elif row["Tool wear [min]"] >= 150:
        suggestions.append("Tool wear is building up, so plan tool inspection soon.")

    if row["Torque [Nm]"] >= 55:
        suggestions.append(
            "Torque is high, so check for excess load, friction, or material blockage."
        )
    elif row["Torque [Nm]"] <= 20:
        suggestions.append(
            "Torque is unusually low, so verify the machine is engaging the load properly."
        )

    if row["Rotational speed [rpm]"] <= 1200 and row["Torque [Nm]"] >= 45:
        suggestions.append(
            "Low speed with higher torque can stress the drive system; inspect motor load."
        )
    elif row["Rotational speed [rpm]"] >= 2200:
        suggestions.append(
            "Rotational speed is high, so check vibration, bearing condition, and balancing."
        )

    temperature_gap = row["Process temperature [K]"] - row["Air temperature [K]"]
    if row["Process temperature [K]"] >= 320:
        suggestions.append(
            "Process temperature is elevated, so check cooling and lubrication."
        )
    if temperature_gap >= 15:
        suggestions.append(
            "The process temperature is much higher than air temperature; inspect heat buildup."
        )

    if row["Type"] == "L" and failure_probability >= 0.20:
        suggestions.append(
            "This is a low quality variant, so use a tighter inspection schedule at this risk level."
        )

    return suggestions


def validate_batch_input(batch_df):
    missing_cols = [
        column for column in REQUIRED_INPUT_COLS if column not in batch_df.columns
    ]
    if missing_cols:
        return f"Missing required columns: {', '.join(missing_cols)}"

    invalid_types = sorted(
        set(batch_df["Type"].astype(str).str.upper().str.strip()) - {"L", "M", "H"}
    )
    if invalid_types:
        return f"Invalid Type values found: {', '.join(invalid_types)}. Use L, M, or H."

    return None


def build_batch_predictions(batch_df, model, scaler, encoder):
    prediction_input = batch_df[REQUIRED_INPUT_COLS].copy()
    prediction_input["Type"] = (
        prediction_input["Type"].astype(str).str.upper().str.strip()
    )

    for column in NUMERICAL_COLS:
        prediction_input[column] = pd.to_numeric(prediction_input[column])

    predictions, probabilities = predict_with_probability(
        prediction_input, model, scaler, encoder
    )

    result_df = batch_df.copy()
    result_df["Failure prediction"] = [
        "Failure likely" if prediction == 1 else "Normal"
        for prediction in predictions
    ]
    result_df["Failure probability"] = [
        round(probability * 100, 2) for probability in probabilities
    ]
    result_df["Risk level"] = [get_risk_label(probability) for probability in probabilities]

    return result_df


st.set_page_config(
    page_title="AI4I Machine Failure Predictor",
    page_icon=":gear:",
    layout="centered",
)

st.title("AI4I Machine Failure Predictor")
st.write("Predict machine failure risk for one machine or a full CSV batch.")

try:
    model, scaler, encoder = load_artifacts(get_artifact_signature())
except FileNotFoundError as exc:
    st.error(f"Missing required model file: {exc.filename}")
    st.stop()
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()

single_tab, batch_tab = st.tabs(["Single Prediction", "Batch Prediction"])

with single_tab:
    with st.form("prediction_form"):
        st.subheader("Machine Details")

        machine_type = st.selectbox(
            "Type",
            options=["L", "M", "H"],
            format_func=lambda value: MACHINE_TYPE_LABELS[value],
            help="The AI4I dataset uses L, M, and H to describe product quality variants.",
        )
        st.caption(
            "L = low quality variant, M = medium quality variant, H = high quality variant."
        )

        air_temp = st.number_input(
            "Air temperature [K]",
            min_value=250.0,
            max_value=350.0,
            value=300.0,
            step=0.1,
        )

        process_temp = st.number_input(
            "Process temperature [K]",
            min_value=250.0,
            max_value=400.0,
            value=310.0,
            step=0.1,
        )

        rotational_speed = st.number_input(
            "Rotational speed [rpm]",
            min_value=0.0,
            max_value=5000.0,
            value=1500.0,
            step=1.0,
        )

        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.1,
        )

        tool_wear = st.number_input(
            "Tool wear [min]",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=1.0,
        )

        submitted = st.form_submit_button("Predict Failure")

    if submitted:
        raw_input = build_input_frame(
            machine_type,
            air_temp,
            process_temp,
            rotational_speed,
            torque,
            tool_wear,
        )

        try:
            predictions, probabilities = predict_with_probability(
                raw_input, model, scaler, encoder
            )
            prediction = predictions[0]
            failure_probability = probabilities[0]

            st.subheader("Prediction Result")
            st.metric("Failure Probability", f"{failure_probability * 100:.2f}%")
            st.progress(min(failure_probability, 1.0))

            risk_level, next_action = get_risk_level(failure_probability)
            st.info(f"Risk level: {risk_level}. {next_action}")

            if prediction == 1:
                st.error("Alert: Machine failure is likely.")
            else:
                st.success("Status: Machine is operating normally.")

            st.subheader("Maintenance Coach")
            st.caption(
                "These suggestions are rule-based guidance built around the model result "
                "and sensor values. They are not an exact diagnosis."
            )
            for suggestion in build_maintenance_suggestions(
                raw_input, failure_probability
            ):
                st.write(f"- {suggestion}")

            with st.expander("Input data used for prediction"):
                st.dataframe(raw_input, hide_index=True)

        except ValueError as exc:
            st.error(f"Invalid input for the trained encoder or scaler: {exc}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with batch_tab:
    st.subheader("Batch CSV Prediction")
    st.write("Upload a CSV with the same input columns used by the single prediction form.")

    sample_df = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 300,
                "Process temperature [K]": 310,
                "Rotational speed [rpm]": 1400,
                "Torque [Nm]": 80,
                "Tool wear [min]": 220,
            },
            {
                "Type": "M",
                "Air temperature [K]": 298,
                "Process temperature [K]": 308,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40,
                "Tool wear [min]": 80,
            },
        ]
    )

    st.download_button(
        "Download Sample CSV",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="ai4i_sample_batch.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload machine readings CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            validation_error = validate_batch_input(batch_df)

            if validation_error:
                st.error(validation_error)
            else:
                result_df = build_batch_predictions(batch_df, model, scaler, encoder)

                total_machines = len(result_df)
                high_risk_count = result_df[
                    result_df["Risk level"].isin(["High", "Critical"])
                ].shape[0]
                critical_count = result_df[
                    result_df["Risk level"] == "Critical"
                ].shape[0]
                average_risk = result_df["Failure probability"].mean()

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Machines", total_machines)
                col2.metric("High/Critical", high_risk_count)
                col3.metric("Critical", critical_count)
                col4.metric("Avg Risk", f"{average_risk:.2f}%")

                st.subheader("Prediction Results")
                st.dataframe(result_df, hide_index=True)

                risk_counts = (
                    result_df["Risk level"]
                    .value_counts()
                    .reindex(["Low", "Medium", "High", "Critical"], fill_value=0)
                )
                st.bar_chart(risk_counts)

                st.download_button(
                    "Download Predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="ai4i_batch_predictions.csv",
                    mime="text/csv",
                )

        except ValueError as exc:
            st.error(f"Could not convert one or more numeric columns: {exc}")
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
