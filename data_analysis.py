import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

print("Starting Data Analysis...")

# --- 1. Load Data ---
try:
    df = pd.read_csv("Engineered_Features.csv")
    print("Successfully loaded 'Engineered_Features.csv'.")
except FileNotFoundError:
    print("Error: 'Engineered_Features.csv' not found. Please try again.")
    exit()

# Define the target variable
target_variable = 'satisfaction_rating'

# --- 2. Analysis 1: How is the Target Variable (satisfaction_rating) distributed? ---
print("\n--- Analysis 1: Target Variable Distribution ---")
print(df[target_variable].describe())

plt.figure(figsize=(10, 5))
sns.histplot(df[target_variable], kde=True, bins=20)
plt.title('Distribution of Satisfaction Rating')
plt.xlabel('Satisfaction Rating (1-5)')
plt.ylabel('Count')
plt.savefig('1_satisfaction_distribution.png')
print("Saved '1_satisfaction_distribution.png'")

# --- 3. Analysis 2: Correlation Heatmap (THE MOST IMPORTANT PLOT) ---
print("\n--- Analysis 2: Numeric Feature Correlation ---")
# Select only the numeric columns
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
numeric_df = df[numeric_cols]

plt.figure(figsize=(12, 8))
# Calculate the correlation matrix
corr_matrix = numeric_df.corr()
# Plot the heatmap
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap of Numeric Features')
plt.savefig('2_correlation_heatmap.png')
print("Saved '2_correlation_heatmap.png'")
print(f"\nCorrelation of features with '{target_variable}':")
print(corr_matrix[target_variable].sort_values(ascending=False))

# --- 4. Analysis 3: Categorical vs. Target (UPDATED) ---
print("\n--- Analysis 3: Categorical Feature Boxplots ---")

# We will check all key low-cardinality categorical features
categorical_features = [
    'season', 
    'day_type', 
    'transport_mode', 
    'destination_type', 
    'preferred_transport_mode'
]

# We ignore high-cardinality features like 'start_location' and 'end_location'
# as a boxplot would be unreadable.

for feature in categorical_features:
    plt.figure(figsize=(12, 7))
    sns.boxplot(x=feature, y=target_variable, data=df)
    
    # Rotate labels if there are many categories
    if df[feature].nunique() > 5:
        plt.xticks(rotation=45)
        
    title = f'Satisfaction Rating by {feature.replace("_", " ").title()}'
    filename = f'3_boxplot_{feature}.png'
    
    plt.title(title)
    plt.savefig(filename)
    print(f"Saved '{filename}'")

print("\n--- Analysis Complete ---")
print("Please check all the saved .png files.")