"""
Car Price Predictor - Flask Backend
=====================================
Run:
    python train_model.py   (only once, to create .pkl files)
    python app.py           (starts the web server)

Then open http://localhost:5000 in your browser.
"""

import os
import json
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join("model", "car_price_model.pkl")
ENCODERS_PATH = os.path.join("model", "label_encoders.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")

model = None
label_encoders = None
scaler = None


def load_models():
    global model, label_encoders, scaler
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model files not found! Please run: python train_model.py"
        )
    model = joblib.load(MODEL_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model loaded successfully")


BRAND_BASE_PRICES = {
    "Maruti Suzuki": 650000, "Hyundai": 800000, "Tata": 750000,
    "Honda": 900000, "Toyota": 1100000, "Mahindra": 950000,
    "Ford": 850000, "Kia": 1050000, "Renault": 700000,
    "MG": 1200000, "Skoda": 1300000, "Volkswagen": 1250000,
    "Nissan": 800000, "Chevrolet": 850000, "Jeep": 2000000,
    "BMW": 5000000, "Audi": 4500000, "Mercedes": 5500000,
}

BRAND_MARKET_DATA = {
    "Maruti Suzuki": {"avgPrice": 550000, "popularModels": ["Swift", "Baleno", "Dzire", "Alto", "WagonR"]},
    "Hyundai": {"avgPrice": 750000, "popularModels": ["i20", "Creta", "Verna", "Tucson", "Venue"]},
    "Tata": {"avgPrice": 700000, "popularModels": ["Nexon", "Altroz", "Harrier", "Safari", "Punch"]},
    "Honda": {"avgPrice": 850000, "popularModels": ["City", "Amaze", "Jazz", "WR-V", "CR-V"]},
    "Toyota": {"avgPrice": 1000000, "popularModels": ["Innova", "Fortuner", "Camry", "Glanza", "Urban Cruiser"]},
    "Mahindra": {"avgPrice": 900000, "popularModels": ["Scorpio", "XUV300", "XUV700", "Thar", "Bolero"]},
    "Kia": {"avgPrice": 1000000, "popularModels": ["Seltos", "Sonet", "Carnival", "Carens"]},
    "BMW": {"avgPrice": 5000000, "popularModels": ["3 Series", "5 Series", "7 Series", "X1", "X5"]},
    "Audi": {"avgPrice": 4500000, "popularModels": ["A4", "A6", "Q3", "Q5", "Q7"]},
    "Mercedes": {"avgPrice": 5500000, "popularModels": ["C-Class", "E-Class", "S-Class", "GLC", "GLE"]},
}

CONDITION_MULTIPLIERS = {"Excellent": 0.95, "Good": 0.82, "Fair": 0.65, "Poor": 0.45}
FUEL_FACTORS = {"Petrol": 70, "Diesel": 75, "Electric": 95, "CNG": 60, "LPG": 55, "Hybrid": 88}


def safe_encode(le, value):
    """Encode a value; fall back to 0 if unseen."""
    try:
        return le.transform([value])[0]
    except ValueError:
        return 0


def predict_price(data):
    brand = data["brand"]
    fuel_type = data["fuelType"]
    transmission = data["transmission"]
    condition = data["condition"]
    year = int(data["year"])
    mileage = float(data["mileage"])
    owner_count = int(data["ownerCount"])
    engine_cc = float(data["engineCC"])
    seats = int(data["seats"])

    brand_enc = safe_encode(label_encoders["brand"], brand)
    fuel_enc = safe_encode(label_encoders["fuel_type"], fuel_type)
    trans_enc = safe_encode(label_encoders["transmission"], transmission)
    cond_enc = safe_encode(label_encoders["condition"], condition)

    num_features = np.array([[year, mileage, owner_count, engine_cc, seats]], dtype=float)
    num_scaled = scaler.transform(num_features)[0]

    features = np.array([[
        brand_enc, fuel_enc, trans_enc, cond_enc,
        num_scaled[0], num_scaled[1], num_scaled[2], num_scaled[3], num_scaled[4]
    ]])

    log_price = model.predict(features)[0]
    predicted_price = int(np.expm1(log_price))

    return predicted_price


def generate_depreciation_data(brand, year):
    current_year = 2025
    base = BRAND_BASE_PRICES.get(brand, 900000)
    data = []
    for y in range(year, min(year + 12, current_year + 2)):
        age = y - year
        if age == 0:
            depr = 1.0
        elif age == 1:
            depr = 0.85
        else:
            depr = 0.85 * (0.90 ** (age - 1))
        data.append({"year": y, "price": int(base * depr)})
    return data


def generate_similar_cars(brand, year, predicted_price):
    import random
    random.seed(brand + str(year))
    base_price = BRAND_BASE_PRICES.get(brand, 900000)
    nearby_brands = [b for b in BRAND_BASE_PRICES
                     if abs(BRAND_BASE_PRICES[b] - base_price) < 600000 and b != brand]
    selected = nearby_brands[:4] if len(nearby_brands) >= 4 else nearby_brands

    cars = []
    conditions_list = ["Excellent", "Good", "Good", "Fair"]
    for i, b in enumerate(selected):
        market = BRAND_MARKET_DATA.get(b, {})
        models = market.get("popularModels", ["Standard"])
        cond = conditions_list[i % len(conditions_list)]
        mult = CONDITION_MULTIPLIERS[cond]
        age = max(1, 2025 - year + random.randint(-1, 2))
        price = int(BRAND_BASE_PRICES.get(b, 900000) * (0.90 ** age) * mult
                    * random.uniform(0.92, 1.08))
        cars.append({
            "brand": b,
            "model": random.choice(models),
            "year": 2025 - age,
            "price": max(price, 60000),
            "condition": cond,
        })
    return cars


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    required = ["brand", "model", "year", "mileage", "fuelType",
                "transmission", "condition", "ownerCount", "engineCC", "seats"]
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        predicted_price = predict_price(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    brand = data["brand"]
    year = int(data["year"])
    condition = data["condition"]

    cond_mult = CONDITION_MULTIPLIERS.get(condition, 0.8)
    current_year = 2025
    age = current_year - year
    market_base = BRAND_MARKET_DATA.get(brand, {}).get("avgPrice", BRAND_BASE_PRICES.get(brand, 900000))
    market_avg = int(market_base * (0.90 ** age) * cond_mult * 0.97)

    age_factor = max(0, 100 - age * 10)
    mileage_factor = max(0, 100 - float(data["mileage"]) / 2000)
    cond_factor = {"Excellent": 95, "Good": 80, "Fair": 60, "Poor": 40}.get(condition, 70)
    brand_factor = min(100, (BRAND_BASE_PRICES.get(brand, 900000) / 55000))
    fuel_factor = FUEL_FACTORS.get(data["fuelType"], 70)
    confidence = min(95, max(55, 75 + (cond_factor - 70) / 5))

    result = {
        "predictedPrice": predicted_price,
        "marketAverage": market_avg,
        "priceRange": {
            "min": int(predicted_price * 0.88),
            "max": int(predicted_price * 1.12),
        },
        "depreciationData": generate_depreciation_data(brand, year),
        "similarCars": generate_similar_cars(brand, year, predicted_price),
        "confidence": round(confidence),
        "factors": {
            "age": round(age_factor),
            "mileage": round(min(100, mileage_factor)),
            "condition": cond_factor,
            "brand": round(min(100, brand_factor)),
            "fuelType": fuel_factor,
        },
    }
    return jsonify(result)


@app.route("/api/brands", methods=["GET"])
def get_brands():
    return jsonify({"brands": list(BRAND_BASE_PRICES.keys())})


if __name__ == "__main__":
    load_models()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "production") != "production"
    print(f"🚗 Car Price Predictor running at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
