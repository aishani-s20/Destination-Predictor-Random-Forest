import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import warnings
import numpy as np
import os

# Suppress warnings
warnings.filterwarnings('ignore')

def load_and_train_model(csv_path):
    """
    Loads data, trains the model, and stores all necessary components.
    This function is designed to be called once by the app.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Error: '{csv_path}' not found.")
    
    # --- 1. Load Data ---
    df = pd.read_csv(csv_path)
    print("Successfully loaded 'Engineered_Features.csv'.")

    # --- 2. Feature Engineering (Encoding) ---
    target_variable = 'satisfaction_rating'
    features_df = df.drop(target_variable, axis=1)
    feature_columns = features_df.columns
    
    print("\nEncoding categorical features for training...")
    X_encoded = pd.get_dummies(features_df, drop_first=True, dtype=int)
    y = df[target_variable]
    trained_columns = X_encoded.columns
    print(f"Model will be trained with {len(trained_columns)} features.")

    # --- 3. Model Training ---
    print("\n--- Training Recommendation Model (Random Forest) ---")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_encoded, y)
    print("Model training complete.")
    
    # Return all the objects the app will need
    return rf_model, df, trained_columns, feature_columns

def get_recommendations(user_inputs, model, original_df, trained_cols, base_feature_cols):
    """
    Generates top 3 recommendations based on user inputs.
    (This is your function, copied directly)
    """
    print("\n--- Generating Recommendations ---")
    
    # 1. Get user's start location
    user_start = user_inputs['start_location']
    
    # 2. Find all candidate trips
    candidate_trips = original_df[original_df['start_location'] == user_start].copy()
    
    if candidate_trips.empty:
        print(f"Sorry, no trips found starting from '{user_start}' in our dataset.")
        return pd.DataFrame()
        
    print(f"Found {len(candidate_trips)} candidate trips starting from '{user_start}'.")
    
    # 3. Create the "test set" from these candidates
    test_df = candidate_trips.copy()
    
    # 4. Add/Overwrite with the user's *contextual* preferences
    broadcast_inputs = user_inputs.copy()
    broadcast_inputs.pop('start_location')
    
    for key, value in broadcast_inputs.items():
        if key in test_df.columns:
            test_df[key] = value
            
    # 5. Ensure column order
    test_df_ordered = test_df[base_feature_cols]
    
    # 6. Encode the prediction data
    encoded_test_df = pd.get_dummies(test_df_ordered, drop_first=True, dtype=int)
    
    # 7. Align Columns (Crucial Step)
    final_test_df = encoded_test_df.reindex(columns=trained_cols, fill_value=0)
    
    # 8. Predict Satisfaction
    predictions = model.predict(final_test_df)
    
    # 9. Format and Rank
    results_df = test_df_ordered.copy()
    results_df['predicted_satisfaction'] = predictions
    
    # 10. We only want to show the most relevant columns
    display_cols = [
        'end_location', 
        'destination_type', 
        'transport_mode', 
        'total_cost', 
        'popularity_score',
        'estimated_travel_time_hr',
        'predicted_satisfaction'
    ]
    final_display_cols = [col for col in display_cols if col in results_df.columns]
    final_results = results_df[final_display_cols]
    
    # 11. Sort and get top 3 unique destinations
    final_results = final_results.sort_values(by='predicted_satisfaction', ascending=False)
    top_unique_results = final_results.drop_duplicates(subset=['end_location', 'destination_type'], keep='first')
    
    return top_unique_results.head(3)