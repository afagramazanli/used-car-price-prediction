
# Used Car Price Prediction

## Project Overview

This project focuses on predicting used car selling prices using Machine Learning techniques.

The goal is to train and evaluate regression models based on vehicle features such as manufacturing year, brand, kilometers driven, fuel type, seller type, transmission, and ownership history.

## Dataset

The dataset contains used car information, including:

- Car name
- Manufacturing year
- Selling price
- Kilometers driven
- Fuel type
- Seller type
- Transmission
- Owner history

A new `brand` feature was extracted from the car name.

## Data Preparation

The following steps were performed:

- Exploratory Data Analysis (EDA)
- Missing value and duplicate checks
- Duplicate removal
- Outlier analysis using the IQR method
- Feature engineering
- Separation of numerical and categorical features

## Machine Learning Models

Three regression models were evaluated:

- DummyRegressor
- LinearRegression
- RandomForestRegressor

## Preprocessing

- OneHotEncoder for categorical features
- ColumnTransformer for preprocessing
- Pipeline for combining preprocessing and modeling
- Train-test split (80% training, 20% testing)

## Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

5-fold cross-validation was also performed using MAE.

## Technologies

- Python
- Pandas
- Scikit-learn

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Project

Make sure the dataset file is in the project directory, then run:

```bash
python main.py
```

## Final Model

RandomForestRegressor was selected as the final model in this project.
