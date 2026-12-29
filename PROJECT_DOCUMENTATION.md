# Crop Yield Prediction Using Machine Learning

## Project Overview
This project predicts crop yield based on agricultural conditions using Machine Learning regression algorithms.

The application allows users to enter agricultural details and receive an estimated crop yield in tonnes per hectare.

**Note:** The project uses a synthetic dataset. Predictions are for educational and demonstration purposes and should not be treated as real-world agricultural advice.

## Objectives
- Predict crop yield using agricultural conditions.
- Compare different Machine Learning regression algorithms.
- Identify how agricultural factors relate to crop yield.
- Provide an interactive prediction application using Streamlit.

## Dataset Description
The dataset contains 4,000 synthetic records with the following features:

- Region
- Crop Type
- Rainfall (mm)
- Temperature (°C)
- Soil Nitrogen
- Soil Phosphorus
- Soil Potassium
- Irrigation Hours per Week
- Yield (tonnes/hectare) — Target Variable

## Machine Learning Algorithms
The following algorithms were implemented:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. K-Nearest Neighbors Regressor

**Selected Model:** Linear Regression

## Model Performance

| Metric | Result |
|---|---:|
| R² Score | 0.7935 |
| MAE | 0.3052 |
| RMSE | 0.3803 |

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- SciPy
- Joblib

## Application Features
- Crop yield prediction
- Crop-wise yield comparison
- Region-wise yield comparison
- Dataset analysis and visualizations
- Model performance comparison

## How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Limitations
- The dataset is synthetic and may not represent actual agricultural conditions.
- Predictions are based on the patterns in the supplied dataset.
- Results should not be considered professional agronomic advice.

## Team Members
- INBANILA K
- KAVYASRI K

## Disclaimer
This project is developed for educational and internship purposes.
