"""
Task 3 - Uber Fare Prediction - Flask App
-------------------------------------------
Loads the trained pipeline saved from Task 2 (fare_amount_model_pipeline.joblib)
and serves a small web UI that:
  1. Collects raw trip details from the user (lat/lon in normal degrees,
     pickup date & time, passenger count, and the 3 categorical conditions).
  2. Re-creates EXACTLY the same engineered features used at training time
     (radian coordinates, hour/day/month/weekday/year, hour_sin/hour_cos,
     haversine distance, bearing, distance to JFK airport).
  3. Feeds a one-row DataFrame with the same column names/order used for
     X_train into the saved pipeline (the pipeline itself contains the
     imputer + scaler + one-hot-encoder + model, so scaling/encoding is
     applied automatically, exactly like in training).
  4. Renders the predicted fare back to the user, or a clear error message
     for missing/invalid input.

IMPORTANT ASSUMPTION (please verify against your Task 1 notebook):
The training data's pickup/dropoff coordinates were stored in RADIANS
(e.g. pickup_longitude = -1.288826 rad ≈ -73.86°, pickup_latitude =
0.710721 rad ≈ 40.72°). This app therefore asks the user for coordinates
in normal degrees (easier to fill in) and converts them to radians before
building the feature row, so the model receives inputs on the same scale
it was trained on. If your Task 1 pipeline used degrees directly, remove
the np.radians() calls marked below.
"""

import math
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# 1) Load the trained pipeline ONCE at startup (not on every request)
# ---------------------------------------------------------------------------
MODEL_PATH = "fare_amount_best_model.joblib"
model_pipeline = joblib.load(MODEL_PATH)

# Exact column lists/order the pipeline was fitted on (from Task 2 notebook)
NUMERICAL_COLS = [
    "pickup_longitude", "pickup_latitude",
    "dropoff_longitude", "dropoff_latitude",
    "passenger_count", "hour", "day", "month", "weekday", "year",
    "jfk_dist", "distance", "bearing", "hour_sin", "hour_cos",
]
CATEGORICAL_COLS = ["Car Condition", "Weather", "Traffic Condition"]
ALL_COLS = NUMERICAL_COLS + CATEGORICAL_COLS

# Dropdown options shown in the UI (edit these to match your exact
# training categories if they differ - OneHotEncoder(handle_unknown="ignore")
# means an unseen label won't crash the app, it will just be ignored).
CAR_CONDITION_OPTIONS = ["Excellent", "Very Good", "Good", "Bad"]
WEATHER_OPTIONS = ["sunny", "cloudy", "windy", "rainy", "stormy"]
TRAFFIC_OPTIONS = ["Flow Traffic", "Congested Traffic", "Dense Traffic"]

# JFK airport coordinates (degrees) - used to compute jfk_dist
JFK_LAT_DEG = 40.6413
JFK_LON_DEG = -73.7781
EARTH_RADIUS_KM = 6371.0


# ---------------------------------------------------------------------------
# 2) Feature engineering helpers (mirrors what Task 1/2 produced)
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """All inputs in RADIANS. Returns great-circle distance in km."""
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return EARTH_RADIUS_KM * c


def bearing_rad(lat1, lon1, lat2, lon2):
    """All inputs in RADIANS. Returns bearing in radians (-pi..pi)."""
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return math.atan2(x, y)


def build_feature_row(form):
    """
    Parses+validates the raw form input and returns a single-row DataFrame
    with the exact columns the pipeline expects. Raises ValueError with a
    user-friendly message on any bad/missing input.
    """
    errors = []

    def get_float(name, min_v=None, max_v=None):
        raw = form.get(name, "").strip()
        if raw == "":
            errors.append(f"'{name}' is required.")
            return None
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"'{name}' must be a number.")
            return None
        if min_v is not None and val < min_v:
            errors.append(f"'{name}' must be >= {min_v}.")
        if max_v is not None and val > max_v:
            errors.append(f"'{name}' must be <= {max_v}.")
        return val

    pickup_lat_deg = get_float("pickup_latitude", -90, 90)
    pickup_lon_deg = get_float("pickup_longitude", -180, 180)
    dropoff_lat_deg = get_float("dropoff_latitude", -90, 90)
    dropoff_lon_deg = get_float("dropoff_longitude", -180, 180)
    passenger_count = get_float("passenger_count", 1, 6)

    pickup_dt_raw = form.get("pickup_datetime", "").strip()
    pickup_dt = None
    if pickup_dt_raw == "":
        errors.append("'pickup_datetime' is required.")
    else:
        try:
            pickup_dt = datetime.fromisoformat(pickup_dt_raw)
        except ValueError:
            errors.append("'pickup_datetime' is not a valid date/time.")

    car_condition = form.get("car_condition", "").strip()
    weather = form.get("weather", "").strip()
    traffic_condition = form.get("traffic_condition", "").strip()
    if car_condition == "":
        errors.append("'Car Condition' is required.")
    if weather == "":
        errors.append("'Weather' is required.")
    if traffic_condition == "":
        errors.append("'Traffic Condition' is required.")

    if errors:
        raise ValueError(" ".join(errors))

    # --- convert coordinates to radians (see assumption note at top) ---
    pickup_lat = math.radians(pickup_lat_deg)
    pickup_lon = math.radians(pickup_lon_deg)
    dropoff_lat = math.radians(dropoff_lat_deg)
    dropoff_lon = math.radians(dropoff_lon_deg)
    jfk_lat = math.radians(JFK_LAT_DEG)
    jfk_lon = math.radians(JFK_LON_DEG)

    # --- date/time engineered features ---
    hour = pickup_dt.hour
    day = pickup_dt.day
    month = pickup_dt.month
    weekday = pickup_dt.weekday()  # Monday=0 ... Sunday=6 (matches pandas .dt.weekday)
    year = pickup_dt.year
    hour_sin = math.sin(2 * math.pi * hour / 24)
    hour_cos = math.cos(2 * math.pi * hour / 24)

    # --- distance / bearing / jfk distance ---
    distance = haversine_km(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    bearing = bearing_rad(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    jfk_dist = haversine_km(pickup_lat, pickup_lon, jfk_lat, jfk_lon)

    row = {
        "pickup_longitude": pickup_lon,
        "pickup_latitude": pickup_lat,
        "dropoff_longitude": dropoff_lon,
        "dropoff_latitude": dropoff_lat,
        "passenger_count": passenger_count,
        "hour": hour,
        "day": day,
        "month": month,
        "weekday": weekday,
        "year": year,
        "jfk_dist": jfk_dist,
        "distance": distance,
        "bearing": bearing,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "Car Condition": car_condition,
        "Weather": weather,
        "Traffic Condition": traffic_condition,
    }
    return pd.DataFrame([row], columns=ALL_COLS)


# ---------------------------------------------------------------------------
# 3) Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "car_options": CAR_CONDITION_OPTIONS,
        "weather_options": WEATHER_OPTIONS,
        "traffic_options": TRAFFIC_OPTIONS,
        "prediction": None,
        "error": None,
        "form_values": {},
    }

    if request.method == "POST":
        context["form_values"] = request.form.to_dict()
        try:
            X_row = build_feature_row(request.form)
            pred = model_pipeline.predict(X_row)[0]
            context["prediction"] = round(float(pred), 2)
        except ValueError as e:
            context["error"] = str(e)
        except Exception:
            # Never let an unexpected error crash the app / show a stack trace
            context["error"] = ("Something went wrong while computing the "
                                 "prediction. Please check your inputs and try again.")

    return render_template("index.html", **context)


if __name__ == "__main__":
    app.run(debug=True)
