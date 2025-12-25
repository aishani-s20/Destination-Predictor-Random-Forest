# Save this as app.py

import streamlit as st
import pandas as pd
import numpy as np
import os
# Import your functions from model.py
from model import load_and_train_model, get_recommendations

# --- Page Configuration ---
st.set_page_config(
    page_title="Travel Destination Finder",
    page_icon="🗺️",
    layout="wide"  # Use wide layout
)

# --- File Path ---
FILE_PATH = 'Engineered_Features.csv'

# --- 1. Load Model & Data (Cached) ---
# This now calls the imported function. Streamlit caches the output.
@st.cache_resource
def load_data():
    return load_and_train_model(FILE_PATH)

# --- 2. Streamlit App UI ---

# --- Title and Header ---
st.title("🗺️ Travel Destination Finder")
st.markdown("Discover your next perfect getaway! Enter your preferences below to find your ideal trip.")
st.markdown("---")

# --- Load Model and Data ---
try:
    # Load the cached objects
    rf_model, df, trained_columns, feature_columns = load_data()
    
    # --- User Inputs (Main Page) ---
    st.subheader('Tell Us About Your Trip! ✨')
    
    # Get unique values from the dataframe for dropdowns
    start_locations = df['start_location'].unique()
    seasons = df['season'].unique()
    day_types = df['day_type'].unique()
    transport_modes = df['preferred_transport_mode'].unique()

    # Create columns for a cleaner layout
    col1, col2 = st.columns(2)

    with col1:
        start_location = st.selectbox('Where are you starting from?', sorted(start_locations))
        season = st.selectbox('What season are you traveling in?', sorted(seasons))
        user_budget = st.number_input('What is your max budget (in ₹)?', min_value=1000, max_value=50000, value=5000, step=500)
        
    with col2:
        day_type = st.selectbox('Weekday or Weekend?', sorted(day_types))
        preferred_transport_mode = st.selectbox('Preferred mode of transport?', sorted(transport_modes))
        # This is the slider you modified
        user_time_constraint_hr = st.slider(
            'How many hours do you want to spend onsite?', 
            min_value=1.0, max_value=24.0, value=12.0, step=0.5
        )
        
    # This is the slider you modified
    popularity_score = st.slider(
        'How crowded do you want the destination to be?',
        min_value=0.0, max_value=1.0, value=0.7, step=0.1,
        help="0.0 = Hidden Gem, 1.0 = Very Popular"
    )

    st.markdown("---") # Add a visual separator

    # --- Generate Recommendations ---
    if st.button('Find My Destination ✈️', use_container_width=True):
        # Collect inputs into the dictionary
        my_preferences = {
            'start_location': start_location,
            'season': season,
            'day_type': day_type,
            'user_budget': user_budget,
            'user_time_constraint_hr': user_time_constraint_hr,
            'preferred_transport_mode': preferred_transport_mode,
            'popularity_score': popularity_score
        }
        
        with st.spinner('Finding the best destinations for you...'):
            # Call the imported recommendation function
            top_recommendations = get_recommendations(
                my_preferences,
                rf_model,
                df,
                trained_columns,
                feature_columns
            )

        # --- Display Results (Below the button) ---
        st.subheader("Here Are Your Top Recommendations!")
        
        if top_recommendations.empty:
            st.warning("Sorry, no trips found matching your exact criteria. Try adjusting your filters!")
        else:
            display_df = top_recommendations.copy()
            
            # Your formatting modifications are preserved
            display_df['predicted_satisfaction'] = display_df['predicted_satisfaction'].map(lambda x: f"{x:.2f} / 5.0")
            display_df['total_cost'] = display_df['total_cost'].map(lambda x: f"₹{x:,.0f}")
            display_df['estimated_travel_time_hr'] = display_df['estimated_travel_time_hr'].map(lambda x: f"{x:.1f} hrs")
            display_df['popularity_score'] = display_df['popularity_score'].map(lambda x: f"{x*100:.0f}%")

            # Your column rename modifications are preserved
            display_df.rename(columns={
                'end_location': 'Destination',
                'destination_type': 'Vibe',
                'transport_mode': 'Transport',
                'total_cost': 'Est. Cost',
                'popularity_score': 'Crowdedness',
                'estimated_travel_time_hr': 'Recommended time to spend',
                'predicted_satisfaction': 'Satisfaction Score'
            }, inplace=True)
            
            st.dataframe(display_df, hide_index=True, use_container_width=True)

    else:
        st.info('Please enter your preferences and click the button above to find your perfect destination.')

# Handle the case where the file isn't found on app start
except FileNotFoundError as e:
    st.error(f"Fatal Error: {e}")
    st.error(f"Please make sure the '{FILE_PATH}' file is in the same directory as 'app.py'.")
    st.stop()
except Exception as e:
    st.error(f"An unexpected error occurred: {e}")
    st.stop()