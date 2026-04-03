
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# 2️⃣ Generate Synthetic Dataset
np.random.seed(42)

dates = pd.date_range(start="2022-01-01", periods=1000)

temperature = np.random.normal(30, 5, 1000)
humidity = np.random.normal(60, 10, 1000)

energy = 200 + temperature*3 - humidity*1.5 + np.random.normal(0, 10, 1000)

data = pd.DataFrame({
    "Date": dates,
    "Temperature": temperature,
    "Humidity": humidity,
    "Energy": energy
})

print("First 5 rows of data:")
print(data.head())


# 3️⃣ Feature Engineering
data["Day"] = data["Date"].dt.day
data["Month"] = data["Date"].dt.month
data["Day_of_Week"] = data["Date"].dt.dayofweek

data = data.drop("Date", axis=1)


# 4️⃣ Define Features & Target
X = data.drop("Energy", axis=1)
y = data["Energy"]


# 5️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 6️⃣ Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# 7️⃣ Predictions
y_pred = model.predict(X_test)


# 8️⃣ Model Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("RMSE:", rmse)
print("R2 Score:", r2)


# 9️⃣ Visualization
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Energy")
plt.ylabel("Predicted Energy")
plt.title("Actual vs Predicted Energy")
plt.show()