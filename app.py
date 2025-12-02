# app.py — Fixed for Flask 2.3+, uses PH_Housing.csv directly
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from flask import Flask, request, jsonify, render_template
import joblib
import os

# Initialize Flask app
app = Flask(__name__)

# Global variables
model = None
scaler = None
feature_columns = ['Bedrooms', 'Bathrooms', 'Floor Area', 'Land Area', 'Latitude', 'Longitude']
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
    df = pd.read_csv('PH_Housing_cleaned_national.csv')

    # Drop rows with missing Price
    df = df.dropna(subset=['Price'])

    # Handle missing values in features
    for col in feature_columns:
        if col in df.columns:
            if df[col].dtype in [np.float64, np.int64]:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(0, inplace=True)

    X = df[feature_columns]
    y = df['Price']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    print("🧠 Training Random Forest...")
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_split=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = model.score(X_test_scaled, y_test)

    print(f"✅ Model trained! RMSE: ₱{rmse:,.0f} | MAE: ₱{mae:,.0f} | R²: {r2:.3f}")

    # Save for next run
    joblib.dump(model, 'rf_house_price_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    _model_initialized = True

# ✅ Replaced @app.before_first_request with safe initialization
@app.before_request
def initialize_model_once():
    load_and_train_model()

@app.route('/')
def home():
    return render_template('index.html')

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

        input_data = np.array([[bedrooms, bathrooms, floor_area, land_area, latitude, longitude]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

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