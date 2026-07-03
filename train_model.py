import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

print("Loading data...")

df = pd.read_csv("data/Food_Delivery_Times.csv")

df["Weather"] = df["Weather"].fillna(df["Weather"].mode()[0])
df["Traffic_Level"] = df["Traffic_Level"].fillna(df["Traffic_Level"].mode()[0])
df["Time_of_Day"] = df["Time_of_Day"].fillna(df["Time_of_Day"].mode()[0])
df["Vehicle_Type"] = df["Vehicle_Type"].fillna(df["Vehicle_Type"].mode()[0])

df["Preparation_Time_min"] = df["Preparation_Time_min"].fillna(
    df["Preparation_Time_min"].mean()
)

df["Courier_Experience_yrs"] = df["Courier_Experience_yrs"].fillna(
    df["Courier_Experience_yrs"].mean()
)

df.drop("Order_ID", axis=1, inplace=True)

x = df.drop("Delivery_Time_min", axis=1)
y = df["Delivery_Time_min"]

x = pd.get_dummies(x, drop_first=True)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

print("Training the Linear Regression model...")

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation Results ---")
print(f"Mean Absolute Error (MAE): {mae:.2f} minutes")
print(f"R2 Score: {r2:.4f}")

sample_delivery = pd.DataFrame({
    "Distance_km": [4.54],
    "Preparation_Time_min": [24],
    "Courier_Experience_yrs": [0.5],
    "Weather_Foggy": [1],
    "Weather_Rainy": [0],
    "Weather_Snowy": [0],
    "Traffic_Level_Low": [0],
    "Traffic_Level_Medium": [0],
    "Time_of_Day_Evening": [0],
    "Time_of_Day_Morning": [0],
    "Time_of_Day_Night": [0],
    "Vehicle_Type_Car": [0],
    "Vehicle_Type_Scooter": [0]
})

sample_delivery = sample_delivery.reindex(
    columns=x.columns,
    fill_value=0
)

predicted_time = model.predict(sample_delivery)

print(
    f"\nPredicted delivery time: {predicted_time[0]:.2f} minutes"
)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)
plt.xlabel("Actual Delivery Time")
plt.ylabel("Predicted Delivery Time")
plt.title("Actual vs Predicted Delivery Time")
plt.show()

residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel("Predicted Delivery Time")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=20)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Distribution of Errors")
plt.show()