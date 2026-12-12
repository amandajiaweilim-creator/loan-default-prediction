
import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from rtdl_revisiting_models import FTTransformer

#page configuration
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("Loan Default Prediction")
st.write(
    "Upload loan application data to estimate the probability "
    "of loan default using the FT-Transformer model."
)

DEPLOY_DIR = "/content/drive/MyDrive/FT_Transformer_Deployment"

# Streamlit caching decorator: to load and initialise an object once and reuse
@st.cache_resource

# reload all the saved files
def load_deployment_artifacts():

    # Load saved preprocessing objects
    raw_input_columns = joblib.load(
        os.path.join(DEPLOY_DIR, "raw_input_columns.joblib")
    )

    feature_names = joblib.load(
        os.path.join(DEPLOY_DIR, "feature_names.joblib")
    )

    numeric_columns = joblib.load(
        os.path.join(DEPLOY_DIR, "numeric_columns.joblib")
    )

    categorical_columns = joblib.load(
        os.path.join(DEPLOY_DIR, "categorical_columns.joblib")
    )

    encoded_feature_names = joblib.load(
        os.path.join(DEPLOY_DIR, "encoded_feature_names.joblib")
    )

    imputer = joblib.load(
        os.path.join(DEPLOY_DIR, "imputer.joblib")
    )

    scaler = joblib.load(
        os.path.join(DEPLOY_DIR, "scaler.joblib")
    )

    missing_config = joblib.load(
        os.path.join(DEPLOY_DIR, "missing_value_config.joblib")
    )

    engineering_config = joblib.load(
        os.path.join(DEPLOY_DIR, "feature_engineering_config.joblib")
    )

    selection_config = joblib.load(
        os.path.join(DEPLOY_DIR, "feature_selection_config.joblib")
    )

    outlier_bounds = joblib.load(
        os.path.join(DEPLOY_DIR, "outlier_bounds.joblib")
    )

    model_config = joblib.load(
        os.path.join(DEPLOY_DIR, "ft_model_config.joblib")
    )

    threshold = float(
        joblib.load(
            os.path.join(DEPLOY_DIR, "ft_threshold_original.joblib")
        )
    )

    # Use CPU for Streamlit Community Cloud
    device = torch.device("cpu")

    # Recreate the trained FT-Transformer architecture
    model = FTTransformer(
        n_cont_features=len(feature_names),
        cat_cardinalities=[],
        d_out=1,
        n_blocks=model_config["n_blocks"],
        d_block=model_config["d_block"],
        attention_n_heads=4,
        attention_dropout=0.1,
        ffn_d_hidden=None,
        ffn_d_hidden_multiplier=4 / 3,
        ffn_dropout=0.1,
        residual_dropout=0.0
    ).to(device)

    # Load trained model weights
    state_dict = torch.load(
        os.path.join(
            DEPLOY_DIR,
            "ft_transformer_ori_deploy.pth"
        ),
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return (
        model,
        device,
        raw_input_columns,
        feature_names,
        numeric_columns,
        categorical_columns,
        encoded_feature_names,
        imputer,
        scaler,
        missing_config,
        engineering_config,
        selection_config,
        outlier_bounds,
        threshold
    )


(
    model,
    device,
    raw_input_columns,
    feature_names,
    numeric_columns,
    categorical_columns,
    encoded_feature_names,
    imputer,
    scaler,
    missing_config,
    engineering_config,
    selection_config,
    outlier_bounds,
    threshold
) = load_deployment_artifacts()

# Data Preprocessing steps
def preprocess_input(input_df):

    df = input_df.copy()

    # Remove target column if it happens to be present.
    # loan_status must not be used as a prediction input.
    df = df.drop(columns=["loan_status"], errors="ignore")

    # Check required raw input columns
    missing_columns = [
        col for col in raw_input_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep the same raw input columns and order
    df = df[raw_input_columns].copy()

    # Convert term and emp_length to numeric values.
    # For values such as '36 months' and '10+ years',
    # extract the numerical part.
    for col in ["term", "emp_length"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.extract(r"(\d+)", expand=False),
                errors="coerce"
            )

    # Convert numerical columns to numeric data types
    for col in df.columns:
        if col not in categorical_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Hnadling Missing Values
    group1 = missing_config["group1_fill_minus1"]

    df[group1] = df[group1].fillna(-1)

    group2 = missing_config["group2_drop_columns"]

    df = df.drop(columns=group2, errors="ignore")

    group3 = missing_config["group3_median_imputation"]

    df[group3] = imputer.transform(df[group3])

    group4 = missing_config["group4_drop_missing_rows"]

    if df[group4].isnull().any().any():
        missing_fields = (
            df[group4]
            .columns[df[group4].isnull().any()]
            .tolist()
        )

        raise ValueError(
            "Please provide values for these required fields: "
            + ", ".join(missing_fields)
        )

    # Feature engineering

    df["LoanToIncomeRatio"] = (
        df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    )

    df["fico_avg"] = (
        df["fico_range_low"] + df["fico_range_high"]
    ) / 2

    if df["LoanToIncomeRatio"].isnull().any():
        raise ValueError(
            "Annual income must be greater than zero."
        )

    # Drop original FICO columns and target
    df = df.drop(
        columns=engineering_config["drop_columns"],
        errors="ignore"
    )

    # Feature selection: Pearson correlation and MI

    columns_to_drop = (
        selection_config["correlation_columns_to_drop"]
        + selection_config["numeric_mi_columns_to_drop"]
        + selection_config["categorical_mi_columns_to_drop"]
    )

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # Outlier capping using training-set bounds

    lower_bounds = outlier_bounds["lower_bounds"]
    upper_bounds = outlier_bounds["upper_bounds"]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = df[col].clip(
                lower=lower_bounds[col],
                upper=upper_bounds[col]
            )

    # One-hot encoding

    encoded_df = pd.get_dummies(
        df[categorical_columns],
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    # Match the encoded columns from model training
    encoded_df = encoded_df.reindex(
        columns=encoded_feature_names,
        fill_value=0
    )

    # Numerical scaling

    numeric_df = df[numeric_columns].copy()

    numeric_scaled = pd.DataFrame(
        scaler.transform(numeric_df),
        columns=numeric_columns,
        index=df.index
    )

    # Combine numeric and categorical features

    processed_df = pd.concat(
        [numeric_scaled, encoded_df],
        axis=1
    )

    # Match exact training feature order
    processed_df = processed_df.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Final validation
    if processed_df.isnull().any().any():
        raise ValueError(
            "Missing values remain after preprocessing."
        )

    if processed_df.shape[1] != len(feature_names):
        raise ValueError(
            "The processed feature count does not match the model."
        )

    return processed_df

# Prediction
def predict_default(processed_df):

    X_tensor = torch.tensor(
        processed_df.values,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        logits = model(X_tensor, None)

        probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

    predictions = (probabilities >= threshold).astype(int)

    return probabilities, predictions

# CSV Upload Interface
st.subheader("Upload Loan Application Data")

st.write(
    "Upload a CSV file containing the required raw loan application "
    "columns. Each row represents one loan application."
)

# Download a CSV template containing the required column names
template_df = pd.DataFrame(columns=raw_input_columns)

st.download_button(
    label="Download CSV Template",
    data=template_df.to_csv(index=False).encode("utf-8"),
    file_name="loan_application_template.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        input_df = pd.read_csv(uploaded_file)

        st.write("Uploaded data preview:")
        st.dataframe(input_df.head())

        if st.button("Predict Loan Default", type="primary"):

            with st.spinner("Processing loan applications..."):

                processed_df = preprocess_input(input_df)

                probabilities, predictions = predict_default(
                    processed_df
                )

                results_df = pd.DataFrame({
                    "Default Probability": probabilities,
                    "Prediction": predictions
                })

                results_df["Prediction"] = (
                    results_df["Prediction"]
                    .map({
                        0: "Likely to Fully Pay",
                        1: "Likely to Default"
                    })
                )

                st.success("Prediction completed!")

                st.subheader("Prediction Results")

                st.dataframe(
                    results_df.style.format({
                        "Default Probability": "{:.2%}"
                    }),
                    use_container_width=True
                )

                # Summary
                default_count = int((predictions == 1).sum())
                fully_paid_count = int((predictions == 0).sum())

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Applications",
                    len(predictions)
                )

                col2.metric(
                    "Likely to Default",
                    default_count
                )

                col3.metric(
                    "Likely to Fully Pay",
                    fully_paid_count
                )

                # Download prediction results
                output_df = input_df.copy()

                output_df["Default Probability"] = probabilities

                output_df["Prediction"] = results_df["Prediction"]

                st.download_button(
                    label="Download Prediction Results",
                    data=output_df.to_csv(index=False).encode("utf-8"),
                    file_name="loan_default_predictions.csv",
                    mime="text/csv"
                )

    except Exception as e:

        st.error(f"Error: {e}")


# Model Information
with st.expander("About the Model"):

    st.write("**Model:** FT-Transformer (Original dataset)")

    st.write(
        "**Classification threshold:** "
        f"{threshold:.4f}"
    )

    st.write(
        "The classification threshold was selected using "
        "the validation dataset by maximising the F1-score."
    )

    st.write(
        "A predicted default probability equal to or greater "
        "than the threshold is classified as likely to default."
    )
