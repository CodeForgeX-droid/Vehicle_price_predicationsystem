"""
Car Price Prediction Model Training Script
==========================================
Trains a Random Forest model on synthetic CarDekho-style data
and saves the following pkl files:
  - model/car_price_model.pkl       (the trained RandomForest model)
  - model/label_encoders.pkl        (LabelEncoders for categorical features)
  - model/scaler.pkl                (StandardScaler for numeric features)

Run this once before starting app.py:
    python train_model.py
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
N = 12000

BRAND_BASE_PRICES = {
    "Maruti Suzuki": 650000,
    "Hyundai": 800000,
    "Tata": 750000,
    "Honda": 900000,
    "Toyota": 1100000,
    "Mahindra": 950000,
    "Ford": 850000,
    "Kia": 1050000,
    "Renault": 700000,
    "MG": 1200000,
    "Skoda": 1300000,
    "Volkswagen": 1250000,
    "Nissan": 800000,
    "Chevrolet": 850000,
    "Jeep": 2000000,
    "BMW": 5000000,
    "Audi": 4500000,
    "Mercedes": 5500000,
}

FUEL_MULTIPLIERS = {
    "Petrol": 1.0,
    "Diesel": 1.1,
    "Electric": 1.4,
    "CNG": 0.85,
    "LPG": 0.80,
    "Hybrid": 1.25,
}

CONDITION_MULTIPLIERS = {
    "Excellent": 0.95,
    "Good": 0.82,
    "Fair": 0.65,
    "Poor": 0.45,
}

TRANSMISSION_MULTIPLIERS = {
    "Manual": 1.0,
    "Automatic": 1.12,
}

BRANDS = list(BRAND_BASE_PRICES.keys())
FUEL_TYPES = list(FUEL_MULTIPLIERS.keys())
CONDITIONS = list(CONDITION_MULTIPLIERS.keys())
TRANSMISSIONS = list(TRANSMISSION_MULTIPLIERS.keys())

BRAND_MODELS = {
    "Maruti Suzuki": ["Swift", "Baleno", "Dzire", "Alto", "WagonR", "Ertiga", "Vitara Brezza", "S-Cross"],
    "Hyundai": ["i20", "Creta", "Verna", "Venue", "Tucson", "Grand i10", "Aura", "Alcazar"],
    "Tata": ["Nexon", "Altroz", "Harrier", "Safari", "Punch", "Tiago", "Tigor", "Hexa"],
    "Honda": ["City", "Amaze", "Jazz", "WR-V", "CR-V", "Civic", "BR-V", "Elevate"],
    "Toyota": ["Innova", "Fortuner", "Camry", "Glanza", "Urban Cruiser", "Yaris", "Corolla", "Land Cruiser"],
    "Mahindra": ["Scorpio", "XUV300", "XUV700", "Thar", "Bolero", "XUV500", "KUV100", "Marazzo"],
    "Ford": ["EcoSport", "Endeavour", "Figo", "Freestyle", "Aspire", "Mustang"],
    "Kia": ["Seltos", "Sonet", "Carnival", "Carens"],
    "Renault": ["Kwid", "Triber", "Duster", "Kiger", "Captur"],
    "MG": ["Hector", "Hector Plus", "ZS EV", "Gloster", "Astor"],
    "Skoda": ["Octavia", "Superb", "Kushaq", "Slavia", "Kodiaq"],
    "Volkswagen": ["Polo", "Vento", "Taigun", "Virtus", "Tiguan"],
    "Nissan": ["Magnite", "Kicks", "Terrano"],
    "Chevrolet": ["Spark", "Beat", "Cruze", "Trailblazer"],
    "Jeep": ["Compass", "Wrangler", "Grand Cherokee", "Meridian"],
    "BMW": ["3 Series", "5 Series", "7 Series", "X1", "X3", "X5"],
    "Audi": ["A4", "A6", "Q3", "Q5", "Q7", "Q8"],
    "Mercedes": ["C-Class", "E-Class", "S-Class", "GLC", "GLE", "GLS"],
}

BRAND_WEIGHTS = {
    "Maruti Suzuki": 0.22,
    "Hyundai": 0.18,
    "Tata": 0.12,
    "Honda": 0.08,
    "Toyota": 0.08,
    "Mahindra": 0.08,
    "Ford": 0.04,
    "Kia": 0.05,
    "Renault": 0.04,
    "MG": 0.03,
    "Skoda": 0.02,
    "Volkswagen": 0.02,
    "Nissan": 0.01,
    "Chevrolet": 0.01,
    "Jeep": 0.01,
    "BMW": 0.005,
    "Audi": 0.005,
    "Mercedes": 0.005,
}
total_w = sum(BRAND_WEIGHTS.values())
BRAND_PROB = [BRAND_WEIGHTS[b] / total_w for b in BRANDS]

print(f"Generating {N} synthetic car listings based on CarDekho market data...")

brands = np.random.choice(BRANDS, N, p=BRAND_PROB)
current_year = 2025
years = np.random.randint(2008, 2025, N)
ages = current_year - years

models_col = [np.random.choice(BRAND_MODELS.get(b, ["Standard"])) for b in brands]
fuel_types = np.random.choice(FUEL_TYPES, N, p=[0.45, 0.30, 0.05, 0.10, 0.05, 0.05])
transmissions = np.random.choice(TRANSMISSIONS, N, p=[0.65, 0.35])
conditions = np.random.choice(CONDITIONS, N, p=[0.20, 0.45, 0.25, 0.10])
owner_counts = np.random.choice([0, 1, 2, 3, 4, 5], N, p=[0.05, 0.40, 0.30, 0.15, 0.07, 0.03])

engine_cc_by_fuel = {
    "Petrol": (800, 2500),
    "Diesel": (1200, 3200),
    "Electric": (0, 0),
    "CNG": (800, 1600),
    "LPG": (800, 1400),
    "Hybrid": (1300, 2500),
}
engine_ccs = []
for ft in fuel_types:
    if ft == "Electric":
        engine_ccs.append(0)
    else:
        lo, hi = engine_cc_by_fuel[ft]
        engine_ccs.append(np.random.randint(lo, hi))
engine_ccs = np.array(engine_ccs)

seats = np.random.choice([4, 5, 7, 8], N, p=[0.05, 0.70, 0.20, 0.05])

def gen_mileage(age, condition):
    base = age * np.random.uniform(8000, 18000)
    if condition == "Excellent":
        base *= 0.7
    elif condition == "Poor":
        base *= 1.3
    return max(0, int(base + np.random.normal(0, 5000)))

mileages = np.array([gen_mileage(a, c) for a, c in zip(ages, conditions)])

def calculate_price(brand, year, mileage, fuel_type, transmission, condition, owner_count, engine_cc, seat):
    base = BRAND_BASE_PRICES[brand]
    age = current_year - year

    if age == 0:
        depr = 1.0
    elif age == 1:
        depr = 0.85
    elif age <= 3:
        depr = 0.88 ** (age - 1) * 0.85
    elif age <= 5:
        depr = 0.90 ** (age - 3) * (0.88 ** 2 * 0.85)
    else:
        depr = 0.92 ** (age - 5) * (0.90 ** 2 * 0.88 ** 2 * 0.85)

    price = base * depr
    price *= FUEL_MULTIPLIERS[fuel_type]
    price *= CONDITION_MULTIPLIERS[condition]
    price *= TRANSMISSION_MULTIPLIERS[transmission]

    mileage_penalty = min(mileage / 200000, 0.35)
    price *= (1 - mileage_penalty)

    owner_penalty = owner_count * 0.04
    price *= (1 - min(owner_penalty, 0.20))

    if engine_cc > 2000:
        price *= 1.1
    elif engine_cc < 1000 and engine_cc > 0:
        price *= 0.92

    if seat > 6:
        price *= 1.08

    noise = np.random.normal(1.0, 0.06)
    price *= noise

    return max(int(price), 50000)

print("Computing prices...")
prices = np.array([
    calculate_price(brands[i], years[i], mileages[i], fuel_types[i],
                    transmissions[i], conditions[i], owner_counts[i],
                    engine_ccs[i], seats[i])
    for i in range(N)
])

df = pd.DataFrame({
    "brand": brands,
    "model": models_col,
    "year": years,
    "mileage": mileages,
    "fuel_type": fuel_types,
    "transmission": transmissions,
    "condition": conditions,
    "owner_count": owner_counts,
    "engine_cc": engine_ccs,
    "seats": seats,
    "price": prices,
})

print(f"Dataset shape: {df.shape}")
print("\nPrice distribution (INR):")
print(df["price"].describe().apply(lambda x: f"₹{x:,.0f}"))

cat_cols = ["brand", "fuel_type", "transmission", "condition"]
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"  {col}: {list(le.classes_)}")

num_cols = ["year", "mileage", "owner_count", "engine_cc", "seats"]
scaler = StandardScaler()
df[["year_sc", "mileage_sc", "owner_sc", "engine_sc", "seats_sc"]] = scaler.fit_transform(df[num_cols])

feature_cols = [
    "brand_enc", "fuel_type_enc", "transmission_enc", "condition_enc",
    "year_sc", "mileage_sc", "owner_sc", "engine_sc", "seats_sc"
]
X = df[feature_cols].values
y = np.log1p(df["price"].values)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

print("\nTraining Random Forest model...")
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_actual = np.expm1(y_pred)
y_test_actual = np.expm1(y_test)

mae = mean_absolute_error(y_test_actual, y_pred_actual)
r2 = r2_score(y_test_actual, y_pred_actual)
print(f"\nModel Performance:")
print(f"  MAE  : ₹{mae:,.0f}")
print(f"  R²   : {r2:.4f}")

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/car_price_model.pkl")
joblib.dump(label_encoders, "model/label_encoders.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\n✅ Saved:")
print("  → model/car_price_model.pkl")
print("  → model/label_encoders.pkl")
print("  → model/scaler.pkl")
print("\nNow run: python app.py")
