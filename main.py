import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

# Our first dataset
data = {
    "size": [50, 60, 75, 90, 100, 120, 150],
    "bedrooms": [1, 2, 2, 3, 3, 3, 4],
    "price": [100000, 120000, 150000, 180000,
              200000, 240000, 300000]
}

df = pd.DataFrame(data)

print(df)

# Features: information used to make predictions
X = df[["size", "bedrooms"]]

# Target: what we want to predict
y = df["price"]

print("\nFeatures:")
print(X)

print("\nTarget:")
print(y)


# Create the model
model = LinearRegression()

# Train the model
# model.fit(X, y)
# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model only on training data
model.fit(X_train, y_train)

print("Model trained successfully!")
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# New house
new_house = pd.DataFrame({
    "size": [120],
    "bedrooms": [3]
})

# Predict price
predicted_price = model.predict(new_house)

print("\nPredicted house price:")
print(f"€{predicted_price[0]:,.2f}")

# Predict test data
y_pred = model.predict(X_test)

print("Actual prices:", list(y_test))
print("Predicted prices:", list(y_pred))

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

print("MAE:", mae)
print("RMSE:", rmse)

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, color="red")

plt.xlabel("Actual Prices (€)")
plt.ylabel("Predicted Prices (€)")
plt.title("House Price Prediction")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.show()