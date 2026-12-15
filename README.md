# Philippine House Price Predictor

**Machine learning web application for estimating residential property prices in the Philippines.**

`Python` · `Flask` · `scikit-learn` · `Pandas` · `NumPy` · `JavaScript` · `Leaflet.js`

[Features](#features) · [Machine learning pipeline](#machine-learning-pipeline) · [Getting started](#getting-started) · [Project team](#project-team)

## Overview

The Philippine House Price Predictor is an academic machine learning project developed by Computer Engineering students. It combines residential property characteristics with geographic coordinates to estimate a property's price in Philippine pesos (PHP).

The project connects a trained Random Forest regression model to an interactive Flask web application. Users can enter property details, select a location on a map, and compare the predicted price with an optional listing price.

## Features

- **Property price estimation:** Predicts a price using bedrooms, bathrooms, floor area, land area and geographic coordinates.
- **Interactive location selection:** Uses Leaflet and OpenStreetMap to capture latitude and longitude directly from a map.
- **Listing price comparison:** Displays whether the entered listing price is above, within or below a 20% band around the model estimate.
- **Data preprocessing:** Handles missing values, removes extreme price-per-square-meter observations and constructs additional model features.
- **Reusable model artifacts:** Loads a saved Random Forest model and feature scaler, or trains them when the saved artifacts are absent.
- **Web interface:** Provides a property input form, formatted peso estimates and a project information page.

## System architecture

```mermaid
flowchart LR
    A[Property form and map] --> B[Flask prediction endpoint]
    B --> C[Feature engineering]
    C --> D[StandardScaler]
    D --> E[Random Forest regressor]
    E --> F[Inverse log transform]
    F --> G[Estimated PHP price]
    G --> H[Optional listing price comparison]
```

## Machine learning pipeline

| Stage | Implementation |
| --- | --- |
| Dataset | `PH_Housing.csv` — 1,500 records in the supplied raw file |
| Cleaning | Drop missing target prices; mode imputation for room counts and median imputation for property areas |
| Outlier filtering | Retain observations between the 1st and 99th percentiles of price per square meter |
| Feature engineering | Add total rooms and bedroom-to-bathroom ratio |
| Target transformation | Train on `log1p(Price)`; convert predictions back to pesos with `expm1` |
| Data split | 80% training, 20% testing; random seed 42 |
| Feature scaling | StandardScaler fitted on the training features |
| Regression | RandomForestRegressor: 250 estimators, maximum depth 25, minimum split 8, minimum leaf size 4 |
| Evaluation | MAE, RMSE and R² calculated on the original peso scale when training runs |

The current training code uses eight inputs: bedrooms, bathrooms, floor area, land area, latitude, longitude, total rooms and room ratio. The supplied cleaned CSV files each contain 1,421 records.

### Reported model performance

| Metric | Value reported on the project's About page |
| --- | ---: |
| R² | 0.917 |
| Mean absolute error (MAE) | ₱5.39 million |
| Root mean squared error (RMSE) | ₱15.98 million |

These are historical values displayed in the application, not results independently reproduced from the supplied model. The About page describes an earlier 150-tree, depth-20 configuration; the current `app.py` training configuration is documented above. The substantial absolute errors mean that the model should not be treated as a precise appraisal tool.

### Feature importance

The repository includes this previously generated feature-importance visualization.

![Existing feature importance chart](feature_importance.png)

The chart is a project artifact; it is not a newly calculated analysis of the current saved model.

## Technologies

| Layer | Tools |
| --- | --- |
| Backend | Python, Flask |
| Machine learning | scikit-learn, Random Forest, joblib |
| Data processing | Pandas, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Mapping | Leaflet.js, OpenStreetMap |

## Getting started

The original runtime file specifies Python 3.14.1. Use an environment compatible with the dependency versions in `requirements.txt`. Internet access is needed for dependency installation and the interactive map's external assets.

```bash
git clone https://github.com/RovictJavier/ph-house-predictor.git
cd ph-house-predictor
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start the local application:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open <http://localhost:5000> in a browser. The application initializes the model on the first request. It loads the included model and scaler if present; otherwise it attempts to train them from the raw CSV. Only load serialized model files you trust, and use the compatible scikit-learn version specified in the requirements.

### Using the predictor

1. Enter bedroom and bathroom counts and floor and land areas in square meters.
2. Select the property's location on the map.
3. Optionally enter an actual listing price.
4. Select **Predict & Analyze Price** to view the estimate and comparison.

To regenerate the cleaned CSV independently, run `python clean_housing_data.py` from the project directory. The main application has its own preprocessing and training routine; it reads the raw CSV when retraining.

## Repository structure

```text
ph-house-predictor/
├── app.py                          # Flask application and ML pipeline
├── clean_housing_data.py           # Standalone data cleaning script
├── PH_Housing.csv                  # Raw dataset
├── PH_Housing_cleaned.csv          # Cleaned dataset
├── PH_Housing_cleaned_national.csv # Dataset with engineered features
├── rf_house_price_model.pkl        # Serialized regression model
├── scaler.pkl                      # Serialized feature scaler
├── feature_importance.png          # Existing model visualization
├── requirements.txt                # Python dependencies
├── runtime.txt                     # Original runtime declaration
├── static/                         # Images and favicon
└── templates/
    ├── index.html                  # Property predictor and map
    └── about.html                  # Project and team information
```

## Limitations

- The model is an academic demonstration, not a certified real estate appraisal or a guarantee of market value.
- Predictions depend on the quality, coverage and representativeness of the supplied dataset; its original source and redistribution license are not identified in the archive.
- The comparison labels describe differences from a model estimate, not independently verified fair market prices.
- The frontend uses external mapping resources. It is not designed as a fully offline application.
- The geographic form is intended for Philippine properties, but the current backend does not enforce geographic boundaries or comprehensive input validation.
- Confirm rights to share the dataset and team photographs before public redistribution.

## Project team

Academic Machine Learning Project · Computer Engineering

| Team member |
| --- |
| Rovict Abie Javier |
| Jacinth Jhon D. Flores |
| Shoan Ray Palitoc |

**Instructor:** Engr. Jodie Ray Fernandez

The application is credited to the team as listed in the original About page. Individual responsibilities have not been established in the supplied archive.
