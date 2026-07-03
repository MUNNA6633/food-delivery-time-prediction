# Food Delivery Time Prediction using Linear Regression

## Project Overview

This project predicts the delivery time of food orders using Machine Learning. A Linear Regression model is trained on historical food delivery data to estimate how long an order will take to reach the customer.

## Problem Statement

Food delivery companies need accurate delivery time estimates to improve customer satisfaction and operational efficiency. This project uses factors such as distance, weather, traffic, time of day, and courier experience to predict delivery time.

## Dataset Features

* Distance_km
* Weather
* Traffic_Level
* Time_of_Day
* Vehicle_Type
* Preparation_Time_min
* Courier_Experience_yrs
* Delivery_Time_min (Target Variable)

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Git and GitHub

## Project Workflow

1. Data Loading
2. Data Cleaning
3. Handling Missing Values
4. Exploratory Data Analysis (EDA)
5. Feature Engineering
6. Train-Test Split
7. Linear Regression Model Training
8. Model Evaluation
9. Visualization of Results

## Installation

Clone the repository:

```bash
git clone https://github.com/YourUsername/food-delivery-time-prediction.git
```

## Run the Project

```bash
python train.py
```

## Results

The model is evaluated using:

* Mean Absolute Error (MAE)
* R² Score
* Actual vs Predicted Plot
* Residual Plot

## Future Improvements

* Try Random Forest Regression
* Try XGBoost Regression
* Deploy using Streamlit
* Add hyperparameter tuning
* Build a web application
