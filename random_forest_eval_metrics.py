import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- 1. Load Data ---
try:
    df = pd.read_csv("Engineered_Features.csv")
    print("Successfully loaded 'Engineered_Features.csv'.")
except FileNotFoundError:
    print("Error: 'Engineered_Features.csv' not found.")
    print("Please make sure the file from the previous step is available.")
    exit()

print(f"Dataset shape: {df.shape}")

# --- 2. Feature Engineering (Encoding) ---
# Identify the target variable and the feature columns (all except target)
target_variable = 'satisfaction_rating'
features_df = df.drop(target_variable, axis=1)

# One-Hot Encode all categorical (object) columns
print("\nEncoding all categorical features...")
X_encoded = pd.get_dummies(features_df, drop_first=True, dtype=int)
y = df[target_variable]

print(f"Total features after encoding: {X_encoded.shape[1]}")

# --- 3. Train-Test Split ---
print("\nSplitting data into training (80%) and testing (20%) sets...")
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# --- 4. Model Training ---
print("\n--- Training Random Forest Regressor ---")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
print("Model training complete.")

# --- 5. Model Evaluation ---
print("\n--- Evaluating Model on Test Data ---")

# Make predictions on the unseen test data
predictions = rf_model.predict(X_test)

# Calculate evaluation metrics
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

# --- 6. Print Evaluation Metrics ---
print("\n--- Random Forest Evaluation Metrics ---")
print("-------------------------------------------------")
print(f"  R-squared (R²):         {r2:.4f}   (Higher is better)")
print(f"  Mean Absolute Error (MAE): {mae:.4f}   (Lower is better)")
print(f"  Mean Squared Error (MSE):  {mse:.4f}   (Lower is better)")
print("-------------------------------------------------")