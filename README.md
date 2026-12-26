# 🚗 Pakistani Used Car Price Predictor

A machine learning project that estimates the listing price of a used car in Pakistan. It covers data analysis, data cleaning, model comparison and a Streamlit web app.

## 🖥️ Application Interface

<img width="914" height="455" alt="image" src="https://github.com/user-attachments/assets/24fb2500-56e7-4acf-ab58-d4fc0dfcf3f9" />

## ✨ Features

- Estimates used car listing prices in PKR
- Supports multiple brands and models
- Handles missing values and categorical data with a scikit-learn pipeline
- Simple web interface built with Streamlit

## 📌 Overview

The goal is to predict a car’s advertised price (PKR) from details such as brand, model, year, engine capacity, mileage, fuel type and location.

## 📊 Dataset

- PakWheels used car listings from Pakistan, with model years from 1990 to 2022
- 76,916 records and 12 input features after cleaning
- Target variable: `price`

## Workflow

1. **Data analysis:** explored brands, models, body types, fuel types and price distribution
2. **Cleaning:** removed the ad ID, duplicate rows, records without a price and one clear price error
3. **Preprocessing:** median imputation for numeric features and ordinal encoding for categorical features, fitted on training data only
4. **Model comparison:** 3-fold cross-validation on the training set
5. **Evaluation:** final test on a 20% hold-out set
6. **Application:** local web app built with Streamlit

## 🤖 Model Comparison

| Model | Mean cross-validation R² |
|---|---|
| **Extra Trees** | **0.906** |
| Random Forest (log target) | 0.881 |
| Histogram Gradient Boosting | 0.879 |
| Random Forest | 0.870 |

## Test Results (Extra Trees)

| Metric | Value |
|---|---|
| R² | 0.905 |
| Mean Absolute Error | PKR 374,615 |
| Root Mean Squared Error | PKR 1,728,972 |

## 🛠️ Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib, Streamlit, Jupyter

## 📂Project Structure

```
Car-price-prediction/
├── data/
│   ├── cars.csv
├── python/
│   ├── data-analysis.ipynb
│   ├── model-training.ipynb
│   └── app.py
├── requirements.txt
└── README.md
```

## Getting Started

1. Clone the repository and open the project folder:
   ```bash
   git clone https://github.com/YOUR-USERNAME/Car-price-prediction.git
   cd Car-price-prediction
   ```
2. Create and activate a virtual environment (Windows):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run all cells in `python/model-training.ipynb`. This trains the model and saves it to `models/`.
5. Start the app:
   ```bash
   cd python
   streamlit run app.py
   ```

## Limitations

- Errors are larger for luxury, rare and electric cars.
- Predictions reflect advertised prices, not final sale prices.
- The data only includes model years up to 2022, so estimates do not reflect today’s market.

## Author
**Irsa Shakeel**  
