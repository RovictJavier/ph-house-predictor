# philippine_house_price_model.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

print("🏠 Philippine House Price Prediction (National Model)")
print("="*60)

# --- 1. Load Data ---
df = pd.read_csv("PH_Housing.csv")
print(f"✅ Loaded {df.shape[0]} rows")

# --- 2. Clean: Drop missing Price, impute others ---
df = df.dropna(subset=['Price'])
for col in ['Bedrooms', 'Bathrooms']:
    if col in df.columns:
        df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else df[col].median(), inplace=True)
for col in ['Floor Area', 'Land Area']:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

df['Bedrooms'] = df['Bedrooms'].astype(int)
df['Bathrooms'] = df['Bathrooms'].astype(int)

# --- 3. Outlier removal via Price_per_sqm (1st–99th percentile) ---
df['Price_per_sqm'] = df['Price'] / df['Floor Area']
Q1 = df['Price_per_sqm'].quantile(0.01)
Q3 = df['Price_per_sqm'].quantile(0.99)
df = df[(df['Price_per_sqm'] >= Q1) & (df['Price_per_sqm'] <= Q3)]
print(f"✅ After cleaning & outlier removal: {df.shape[0]} rows")

# --- 4. Feature Engineering ---
df['TotalRooms'] = df['Bedrooms'] + df['Bathrooms']
df['RoomRatio'] = df['Bedrooms'] / (df['Bathrooms'].replace(0, 1))
df['Log_Price'] = np.log1p(df['Price'])

# --- 5. Prepare Features ---
features = [
    'Bedrooms', 'Bathrooms', 'Floor Area', 'Land Area',
    'Latitude', 'Longitude', 'TotalRooms', 'RoomRatio'
]
X = df[features]
y = df['Log_Price']  # log target for better performance

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 6. Train Random Forest ---
print("\n🧠 Training Random Forest...")
rf = RandomForestRegressor(
    n_estimators=250,
    max_depth=20,
    min_samples_split=8,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# --- 7. Evaluate (in ₱) ---
y_pred_log = rf.predict(X_test)
y_pred = np.expm1(y_pred_log)        # back to ₱
y_test_actual = np.expm1(y_test)

rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
mae = mean_absolute_error(y_test_actual, y_pred)
r2 = r2_score(y_test_actual, y_pred)

print(f"\n📊 PERFORMANCE (in ₱):")
print(f"   RMSE: ₱{rmse:,.0f}")
print(f"   MAE:  ₱{mae:,.0f}")
print(f"   R²:   {r2:.3f}")

# --- 8. Feature Importance Plot ---
importances = rf.feature_importances_
feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values('Importance')
feat_df.plot(x='Feature', y='Importance', kind='barh', title='Feature Importance')
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("\n📈 Feature importance plot saved as 'feature_importance.png'")

# --- 9. Save outputs ---
df.to_csv("PH_Housing_cleaned_national.csv", index=False)
joblib.dump(rf, "rf_ph_housing_model.pkl")
print("\n💾 Saved cleaned data and model.")