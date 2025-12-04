# app.py — Enhanced for Accuracy: Log-transform, Outlier Removal, Feature Engineering
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from flask import Flask, request, jsonify, render_template
import joblib
import os

# Initialize Flask app
app = Flask(__name__)

# Global variables
model = None
scaler = None
# 🔥 Updated feature list (includes engineered features)
feature_columns = [
    'Bedrooms', 'Bathrooms', 'Floor Area', 'Land Area',
    'Latitude', 'Longitude', 'TotalRooms', 'RoomRatio'
]
_model_initialized = False

def load_and_train_model():
    global model, scaler, _model_initialized
    if _model_initialized:
        return

    # Check if pre-saved model exists
    if os.path.exists('rf_house_price_model.pkl') and os.path.exists('scaler.pkl'):
        print("✅ Loading saved model and scaler...")
        model = joblib.load('rf_house_price_model.pkl')
        scaler = joblib.load('scaler.pkl')
        _model_initialized = True
        return

    # --- Load and clean raw data ---
    print("🔄 Loading and cleaning PH_Housing.csv...")
    df = pd.read_csv('PH_Housing.csv')  # Use raw data

    # Drop rows with missing Price
    df = df.dropna(subset=['Price'])

    # Handle missing values
    for col in ['Bedrooms', 'Bathrooms']:
        if col in df.columns:
            mode_val = df[col].mode()
            df[col].fillna(mode_val[0] if not mode_val.empty else df[col].median(), inplace=True)
    for col in ['Floor Area', 'Land Area']:
        if col in df.columns:
            df[col].fillna(df[col].median(), inplace=True)

    # Ensure integers
    df['Bedrooms'] = df['Bedrooms'].astype(int)
    df['Bathrooms'] = df['Bathrooms'].astype(int)

    # 🔥 OUTLIER REMOVAL: Price_per_sqm (1st–99th percentile)
    df['Price_per_sqm'] = df['Price'] / df['Floor Area']
    Q1 = df['Price_per_sqm'].quantile(0.01)
    Q3 = df['Price_per_sqm'].quantile(0.99)
    df = df[(df['Price_per_sqm'] >= Q1) & (df['Price_per_sqm'] <= Q3)]

    # 🔥 FEATURE ENGINEERING
    df['TotalRooms'] = df['Bedrooms'] + df['Bathrooms']
    df['RoomRatio'] = df['Bedrooms'] / (df['Bathrooms'].replace(0, 1))
    df['Log_Price'] = np.log1p(df['Price'])  # Log-transform target

    X = df[feature_columns]
    y = df['Log_Price']  # Train on log scale

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    print("🧠 Training Enhanced Random Forest...")
    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=25,
        min_samples_split=8,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate in ORIGINAL ₱ SCALE
    y_pred_log = model.predict(X_test_scaled)
    y_pred = np.expm1(y_pred_log)        # Back to ₱
    y_test_actual = np.expm1(y_test)     # Back to ₱

    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
    mae = mean_absolute_error(y_test_actual, y_pred)
    r2 = r2_score(y_test_actual, y_pred)

    print(f"✅ Model trained! RMSE: ₱{rmse:,.0f} | MAE: ₱{mae:,.0f} | R²: {r2:.3f}")

    # Save for next run
    joblib.dump(model, 'rf_house_price_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    _model_initialized = True

# Initialize model on first request
@app.before_request
def initialize_model_once():
    load_and_train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        bedrooms = float(data['bedrooms'])
        bathrooms = float(data['bathrooms'])
        floor_area = float(data['floor_area'])
        land_area = float(data['land_area'])
        latitude = float(data['latitude'])
        longitude = float(data['longitude'])

        # 🔥 Add engineered features for prediction
        total_rooms = bedrooms + bathrooms
        room_ratio = bedrooms / (bathrooms if bathrooms != 0 else 1)

        input_data = np.array([[
            bedrooms, bathrooms, floor_area, land_area,
            latitude, longitude, total_rooms, room_ratio
        ]])
        input_scaled = scaler.transform(input_data)
        prediction_log = model.predict(input_scaled)[0]
        prediction = np.expm1(prediction_log)  # Invert log transform

        prediction_rounded = round(prediction)
        return jsonify({
            'success': True,
            'prediction': prediction_rounded,
            'formatted_price': f"₱{prediction_rounded:,.0f}"
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f"Prediction failed: {str(e)}"
        }), 400

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)