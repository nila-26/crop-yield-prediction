
import streamlit as st
import pandas as pd
import joblib
import os
from scipy.sparse import hstack

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌱",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #f4f8f2;
}
h1, h2, h3 {
    color: #245c36;
}
div.stButton > button {
    background-color: #267442;
    color: white;
    border-radius: 8px;
    font-weight: bold;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL FILES
model = joblib.load("crop_yield_model.pkl")
scaler = joblib.load("crop_yield_scaler.pkl")
encoder = joblib.load("crop_yield_encoder.pkl")
numeric_features = joblib.load("numeric_features.pkl")
categorical_features = joblib.load("categorical_features.pkl")

# LOAD DATASET
dataset = None

if os.path.exists("04_crop_yield.csv"):
    dataset = pd.read_csv("04_crop_yield.csv")

# SIDEBAR
st.sidebar.title("🌱 Crop Yield System")
st.sidebar.write("Agricultural Prediction Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict Yield", "Dataset Analysis",
     "Model Performance", "About Project"]
)

# HOME PAGE
if page == "Home":

    st.title("🌱 Crop Yield Prediction")
    st.subheader("Machine Learning Based Agricultural Analysis")

    st.write("""
    Predict crop yield based on rainfall, temperature,
    soil nutrients, irrigation, crop type and region.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "4,000")
    col2.metric("Crop Types", "5")
    col3.metric("Regions", "5")

    st.subheader("Application Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🌾 Predict crop yield")
        st.info("📊 Analyze crop performance")

    with col2:
        st.info("🌍 Compare regions")
        st.info("🤖 Explore model performance")

    st.success("Select Predict Yield from the sidebar to begin.")

# PREDICTION PAGE
elif page == "Predict Yield":

    st.title("🌾 Crop Yield Prediction")
    st.write("Enter the agricultural details below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Crop Information")

            region = st.selectbox(
                "Select Region",
                ["north", "south", "east", "west", "central"]
            )

            crop_type = st.selectbox(
                "Select Crop",
                ["wheat", "cotton", "rice", "millet", "maize"]
            )

            rainfall = st.number_input(
                "Rainfall (mm)", 250.5, 1499.8, 800.0
            )

            temperature = st.number_input(
                "Temperature (°C)", 13.5, 40.6, 25.0
            )

        with col2:

            st.subheader("Soil and Irrigation")

            nitrogen = st.number_input(
                "Soil Nitrogen", 10.0, 119.9, 50.0
            )

            phosphorus = st.number_input(
                "Soil Phosphorus", 5.0, 80.0, 30.0
            )

            potassium = st.number_input(
                "Soil Potassium", 20.1, 149.9, 60.0
            )

            irrigation = st.number_input(
                "Irrigation Hours per Week", 0.0, 12.0, 5.0
            )

        submitted = st.form_submit_button(
            "Predict Crop Yield",
            use_container_width=True
        )

    if submitted:

        numeric_data = pd.DataFrame([[
            rainfall, temperature, nitrogen,
            phosphorus, potassium, irrigation
        ]], columns=numeric_features)

        categorical_data = pd.DataFrame([[
            region, crop_type
        ]], columns=categorical_features)

        scaled_data = scaler.transform(numeric_data)
        encoded_data = encoder.transform(categorical_data)

        input_data = hstack([scaled_data, encoded_data])

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("Prediction Result")

        st.success(
            f"Predicted Crop Yield: {prediction:.2f} tonnes/hectare"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Crop", crop_type.title())
        col2.metric("Region", region.title())
        col3.metric("Predicted Yield", f"{prediction:.2f} t/ha")

        st.caption(
            "This is a machine learning estimate, not a guaranteed yield."
        )

# DATASET ANALYSIS PAGE
elif page == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    if dataset is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(dataset))
        col2.metric("Crop Types", dataset["crop_type"].nunique())
        col3.metric("Regions", dataset["region"].nunique())

        st.subheader("Dataset Preview")
        st.dataframe(dataset.head(10), use_container_width=True)

        st.subheader("Average Yield by Crop")

        crop_yield = dataset.groupby(
            "crop_type"
        )["yield_tonnes_hectare"].mean()

        st.bar_chart(crop_yield)

        st.subheader("Average Yield by Region")

        region_yield = dataset.groupby(
            "region"
        )["yield_tonnes_hectare"].mean()

        st.bar_chart(region_yield)

        st.subheader("Feature Distribution")

        feature = st.selectbox(
            "Select Feature",
            [
                "rainfall_mm",
                "temperature_c",
                "soil_nitrogen",
                "soil_phosphorus",
                "soil_potassium",
                "irrigation_hours_week"
            ]
        )

        st.bar_chart(
            dataset[feature].value_counts(
                bins=10
            ).sort_index()
        )

        st.subheader("Observed vs Model-Estimated Yield")

        numeric_data = dataset[numeric_features]
        categorical_data = dataset[categorical_features]

        scaled_data = scaler.transform(numeric_data)
        encoded_data = encoder.transform(categorical_data)

        all_data = hstack([scaled_data, encoded_data])
        estimates = model.predict(all_data)

        comparison = pd.DataFrame({
            "Observed Yield": dataset["yield_tonnes_hectare"],
            "Model Estimate": estimates
        })

        st.scatter_chart(
            comparison,
            x="Observed Yield",
            y="Model Estimate"
        )

        st.caption(
            "This comparison uses the full dataset and is descriptive, "
            "not an independent test-set evaluation."
        )

    else:
        st.warning(
            "Upload 04_crop_yield.csv into the same folder "
            "to view dataset analysis."
        )

# MODEL PERFORMANCE PAGE
elif page == "Model Performance":

    st.title("🤖 Model Performance")

    st.subheader("Best Model: Linear Regression")

    col1, col2, col3 = st.columns(3)

    col1.metric("R² Score", "0.7935")
    col2.metric("MAE", "0.3052")
    col3.metric("RMSE", "0.3803")

    results = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
            "KNN"
        ],
        "Testing R2": [
            0.793509,
            0.560726,
            0.778466,
            0.706995
        ]
    })

    st.subheader("Model Comparison")
    st.dataframe(results, use_container_width=True)

    st.bar_chart(results.set_index("Model"))

    st.caption("Metrics are from the original 80:20 train-test evaluation.")

# ABOUT PROJECT PAGE
elif page == "About Project":

    st.title("ℹ️ About This Project")

    st.subheader("Project Objective")

    st.write("""
    This project predicts crop yield using machine learning
    based on agricultural and environmental conditions.
    """)

    st.subheader("Input Features")

    st.write("""
    - Region
    - Crop type
    - Rainfall
    - Temperature
    - Soil Nitrogen
    - Soil Phosphorus
    - Soil Potassium
    - Irrigation hours per week
    """)

    st.subheader("Algorithms Used")

    st.write("""
    1. Linear Regression
    2. Decision Tree Regressor
    3. Random Forest Regressor
    4. K-Nearest Neighbors Regressor
    """)

    st.subheader("Assumptions")

    st.write("""
    - Predictions depend on patterns learned from the dataset.
    - Input values should be within the dataset's supported ranges.
    - The provided agricultural information is assumed to be accurate.
    """)

    st.subheader("Limitations")

    st.write("""
    - The dataset may not represent all real-world farming conditions.
    - Pests, crop varieties, weather changes and farming practices
      can affect actual yield.
    - Predictions are estimates and may differ from actual harvests.
    """)

    st.warning(
        "This is an educational machine learning project. "
        "Predictions are not professional agronomic advice."
    )

    st.caption("Crop Yield Prediction | Internship Project")

