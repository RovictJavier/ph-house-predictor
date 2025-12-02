# Step 1: Import libraries
import pandas as pd
import numpy as np

# Step 2: Load the dataset
print("🔍 Loading PH_Housing.csv...")
df = pd.read_csv("PH_Housing.csv")
print(f"✅ Original dataset shape: {df.shape}")

# Step 3: Drop rows where Price is missing (target variable)
df = df.dropna(subset=['Price'])
print(f"✅ After dropping missing Price: {df.shape}")

# Step 4: Handle missing values in key features
# Impute numerical columns
numeric_cols = ['Bedrooms', 'Bathrooms', 'Floor Area', 'Land Area']
for col in numeric_cols:
    if col in df.columns:
        if col in ['Bedrooms', 'Bathrooms']:
            # Use mode (most frequent) for integer-like counts
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col].fillna(mode_val[0], inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)
        else:
            # Use median for continuous variables
            df[col].fillna(df[col].median(), inplace=True)

# Convert Bedrooms and Bathrooms to integers
for col in ['Bedrooms', 'Bathrooms']:
    if col in df.columns:
        df[col] = df[col].astype(int)

# Step 5: Create Price_per_sqm for outlier detection
df['Price_per_sqm'] = df['Price'] / df['Floor Area']

# Step 6: Remove extreme outliers using IQR (1st to 99th percentile for stability)
print("\n📊 Removing outliers using Price_per_sqm (1st–99th percentile)...")
Q1 = df['Price_per_sqm'].quantile(0.01)
Q3 = df['Price_per_sqm'].quantile(0.99)
df = df[(df['Price_per_sqm'] >= Q1) & (df['Price_per_sqm'] <= Q3)]
print(f"✅ After outlier removal: {df.shape}")

# Step 7: Final check for any remaining critical missing values
final_missing = df[['Bedrooms', 'Bathrooms', 'Floor Area', 'Land Area', 'Price']].isnull().sum()
print("\n📋 Final missing values in key columns:")
print(final_missing)

# Optional: Save cleaned data
df.to_csv("PH_Housing_cleaned.csv", index=False)
print("\n💾 Cleaned dataset saved as 'PH_Housing_cleaned.csv'")

# Show sample of cleaned data
print("\n👀 Sample of cleaned data:")
print(df.head())    