# 🏡 End-to-End AI House Price Predictor

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-brightgreen.svg)

## 📌 Project Overview
This repository contains a complete, production-ready Machine Learning pipeline for predicting house prices based on the famous Kaggle "House Prices - Advanced Regression Techniques" dataset. 

This project goes beyond simple model training. It demonstrates **Data-Centric AI principles**, rigorous feature engineering, handling of mathematical illusions (like cardinality dilution), and deployment of a generalized model using a highly interactive **Streamlit web application**.

## 🧠 Model Architecture & Methodology

The core of this project is built upon a robust, mathematically sound Scikit-Learn `Pipeline`. 

1.  **Smart Preprocessing:**
    * **Numerical Features:** Imputed using median strategies and transformed using `PowerTransformer(method='yeo-johnson')` to handle skewness and approximate normal distributions.
    * **Categorical Features:** Constant imputation for missing values followed by `OneHotEncoder(handle_unknown='ignore')`.
2.  **Automated Feature Selection:**
    * To combat the "Curse of Dimensionality" (80+ initial features), an automated `SelectFromModel` was implemented. This mathematically filters out noise and retains only the most impactful variables, drastically improving model speed and reducing overfitting.
3.  **The Core Algorithm:**
    * **Gradient Boosting Regressor** (`GradientBoostingRegressor`).
    * Strict regularization parameters applied (`max_depth=3`, `min_samples_leaf=10`, `subsample=0.8`) to successfully eliminate overfitting, bridging the gap between training and testing error metrics.
4.  **Target Transformation:**
    * The entire pipeline is wrapped inside a `TransformedTargetRegressor` applying a logarithmic transformation (`np.log1p`) to the target variable (`SalePrice`) to stabilize variance and optimize the model for Kaggle's evaluation metric (RMSLE).

## 🏆 Performance Metrics
* **Test R2 Score:** ~ 0.925 
* **Cross-Validation RMSLE:** ~ 0.117 
* *(This score places the model in a highly competitive tier on the Kaggle leaderboard for single-model architectures).*

## 💻 The Web App (Production Deployment)
To prove the model's generalized capability and provide a clean User Experience (UX), a Streamlit app (`app.py`) was developed. 

Instead of overwhelming the user with 80+ inputs, the app utilizes the power of the trained `SimpleImputer` within the pipeline. It requests only the **Top 12 High-Impact Features** (derived from mathematical Feature Importance analysis), seamlessly passing `NaN` for the rest.

### Key Features of the App:
* Interactive sliders and dropdowns for intuitive data entry.
* Wide-layout design for a clean, professional dashboard feel.
* Real-time price inference using the serialized `.pkl` models.

## 🚀 How to Run Locally

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Mubashir-Uddin-AI/House-Price-Predictor
    cd House-Price-Predictor
    ```

2.  **Install dependencies:**
    *(Make sure you have created a virtual environment first)*
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Streamlit App:**
    ```bash
    streamlit run app.py
    ```
    ```bash
    python -m streamlit run app.py
    ```


## 📂 Project Structure
```text
📦 House_Price_Prediction
 ┣ 📜 app.py                                   # The Streamlit Front-End Web App
 ┣ 📜 house_price_prediction_pipeline.ipynb    # Main Training & Architecture Notebook
 ┣ 📜 house_price_model.pkl                    # Serialized ML Pipeline
 ┣ 📜 model_columns.pkl                        # Serialized Training Columns for Imputation
 ┣ 📜 train.csv                                # Raw Training Data
 ┣ 📜 output_report.html                       # Comprehensive EDA Report
 ┗ 📜 README.md                                # Project Documentation