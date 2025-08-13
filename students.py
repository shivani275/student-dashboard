import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Read dataset
df = pd.read_csv("students.csv")

# Calculate averages
df["Averages"] = df[["Math", "Science", "English"]].mean(axis=1)

# ----- ML Model -----
X = df[["Math", "Science", "English"]]  # features
y = df["Averages"]  # target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model performance
print("\nModel Performance:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Example prediction
sample = [[90, 85, 80]]  # Math, Science, English
predicted_avg = model.predict(sample)[0]
print(f"\nPredicted Average for {sample}: {predicted_avg:.2f}")

# ----- Visualization -----
plt.figure(figsize=(8,5))
sns.barplot(x=df["Name"], y=df["Averages"])
plt.title("Average Score per Student")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(data=df[["Math", "Science", "English"]])
plt.title("Score Distribution per Subject")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df["Averages"], bins=5, kde=True)
plt.title("Distribution of Average Scores")
plt.tight_layout()
plt.show()
