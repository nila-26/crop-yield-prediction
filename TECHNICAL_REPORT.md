# TECHNICAL REPORT
# Crop Yield Prediction Based on Agricultural Conditions Using Machine Learning

## 1. Introduction

Agriculture plays an important role in food production. Crop yield depends on several factors, including rainfall, temperature, soil nutrients and irrigation.

This project uses Machine Learning regression algorithms to estimate crop yield based on agricultural conditions. A Streamlit application is developed to make predictions through a user-friendly interface.

## 2. Problem Statement

Predicting crop yield based on agricultural conditions is challenging because multiple environmental and soil-related factors influence production.

The objective of this project is to develop a Machine Learning model that estimates crop yield using the available agricultural input features.

## 3. Project Objectives

- Develop a crop yield prediction model.
- Analyze agricultural features affecting crop yield.
- Compare multiple regression algorithms.
- Select a suitable model based on evaluation metrics.
- Develop an interactive Streamlit application.

## 4. Dataset Description

The project uses the supplied synthetic dataset named `04_crop_yield.csv`.

- Number of records: 4,000
- Number of columns: 9
- Problem type: Regression
- Target variable: `yield_tonnes_hectare`

### Input Features

1. Region
2. Crop Type
3. Rainfall (mm)
4. Temperature (°C)
5. Soil Nitrogen
6. Soil Phosphorus
7. Soil Potassium
8. Irrigation Hours per Week

### Target Variable

`yield_tonnes_hectare` represents the estimated crop yield in tonnes per hectare.

## 5. Data Preprocessing

The following preprocessing steps were performed:

- Dataset inspection and verification.
- Separation of input features and target variable.
- Train-test splitting using an 80:20 ratio.
- StandardScaler was used for numerical features.
- OneHotEncoder was used for categorical features.
- Processed numerical and categorical features were combined using SciPy's hstack.

The preprocessing objects were saved for reuse during prediction.

## 6. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset.

The analysis included:

- Checking missing values.
- Checking duplicate records.
- Analyzing numerical feature distributions.
- Examining outliers using the IQR method.
- Comparing average crop yields.
- Comparing average yield across regions.

## 7. Machine Learning Algorithms

Four regression algorithms were implemented:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. K-Nearest Neighbors Regressor

The models were trained using the training dataset and evaluated using the test dataset.

## 8. Model Evaluation

The following evaluation metrics were used:

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### Model Comparison Results

| Model | Training R² | Testing R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | 0.8049 | 0.7935 | 0.3052 | 0.3803 |
| Decision Tree | 1.0000 | 0.5607 | 0.4380 | 0.5546 |
| Random Forest | 0.9705 | 0.7785 | 0.3178 | 0.3939 |
| KNN | 0.7935 | 0.7070 | 0.3597 | 0.4530 |

### Selected Model

Linear Regression was selected based on its test performance.

- Testing R² Score: 0.7935
- MAE: 0.3052
- RMSE: 0.3803

## 9. Streamlit Application

An interactive web application was developed using Streamlit.

### Main Features

- Home page with project information.
- Crop yield prediction based on user inputs.
- Dataset analysis and visualizations.
- Crop-wise and region-wise yield comparisons.
- Model performance comparison.
- Project assumptions and limitations.

The application loads the saved model and preprocessing objects to generate predictions.

## 10. Testing

The application was tested using different agricultural input values.

The testing included:

- Entering different crop types and regions.
- Changing rainfall and temperature values.
- Providing different soil nutrient values.
- Testing irrigation hours.
- Checking input range restrictions.
- Verifying the displayed predictions and application pages.

## 11. Limitations

- The dataset is synthetic and does not contain genuine field-collected agricultural measurements.
- The dataset does not represent actual geographical and historical farming conditions.
- Model predictions may not reflect real-world crop production.
- The model should not be used as a substitute for professional agricultural advice.

## 12. Future Scope

- Integrate real-world agricultural datasets.
- Include additional soil and environmental parameters.
- Improve model performance using larger datasets.
- Explore weather data integration.
- Deploy the application for wider accessibility.

## 13. Conclusion

This project demonstrates the use of Machine Learning regression algorithms for crop yield prediction.

Four algorithms were implemented and compared using evaluation metrics. Linear Regression achieved the best test performance among the models evaluated.

A Streamlit application was developed to provide an interactive interface for crop yield estimation.

The project provides an educational demonstration of Machine Learning in agriculture, with the limitation that its predictions are based on synthetic data.

## 14. Team Members

- Member 1: INBANILA K
- Member 2: KAVYASRI K

## 15. Technologies Used

Python, Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Joblib and Streamlit.
