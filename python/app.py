from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")

st.markdown("<h1 style='text-align: center;'>🚗 Car Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Find the estimated listing price of a used car in Pakistan.</p>", unsafe_allow_html=True)
st.divider()

@st.cache_resource(show_spinner="Training the model, please wait...")
def load():
    path = Path(__file__).resolve().parent.parent / "data" / "cars.csv"
    df = pd.read_csv(path).drop(columns="addref").drop_duplicates().dropna(subset=["price"])
    df = df[df["price"] < 500_000_000]
    df = df.rename(columns={"make": "brand", "year": "manufacturing_year", "engine": "engine_cc",
                            "mileage": "mileage_km", "fuel": "fuel_type", "body": "body_type",
                            "assembly": "assembly_type", "registered": "registration_location"})
    num = ["engine_cc", "manufacturing_year", "mileage_km"]
    cat = [c for c in df.columns if c not in num + ["price"]]
    for c in cat:
        df[c] = df[c].str.strip()
    df["color"] = df["color"].str.lower()

    X, y = df.drop(columns="price"), df["price"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat),
    ])
    model = Pipeline([("preprocessor", prep), ("model", ExtraTreesRegressor(
        n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=42))])
    model.fit(X_train, y_train)
    return model, X_train

model, data = load()

def options(frame, col):
    # most common choice comes first
    return frame[col].fillna("Unknown").astype(str).value_counts().index.tolist()

row = {}
left, right = st.columns(2, gap="large")

with left:
    st.subheader("🚘 Car Details")
    row["brand"] = st.selectbox("Brand", options(data, "brand"))
    by_brand = data[data["brand"] == row["brand"]]
    row["model"] = st.selectbox("Model", options(by_brand, "model"))
    similar = by_brand[by_brand["model"] == row["model"]]
    row["body_type"] = st.selectbox("Body type", options(similar, "body_type"))
    row["manufacturing_year"] = st.slider("Year", 1990, 2022, 2018)
    row["color"] = st.selectbox("Color", options(data, "color"))

with right:
    st.subheader("⚙️ Engine & Usage")
    engine = similar["engine_cc"].median()
    row["engine_cc"] = st.number_input("Engine (cc)", 0, 15000, 1300 if pd.isna(engine) else int(engine))
    row["mileage_km"] = st.number_input("Mileage (km)", 0, 1000000, 50000, step=5000)
    row["transmission"] = st.radio("Transmission", options(similar, "transmission"), horizontal=True)
    row["fuel_type"] = st.radio("Fuel", options(similar, "fuel_type"), horizontal=True)
    row["assembly_type"] = st.radio("Assembly", options(similar, "assembly_type"), horizontal=True,
                                    format_func=lambda v: "Local" if v == "Unknown" else v)

st.subheader("📍 Location")
city_col, reg_col = st.columns(2, gap="large")
row["city"] = city_col.selectbox("City", options(data, "city"))
row["registration_location"] = reg_col.selectbox("Registered in", options(data, "registration_location"))
st.divider()

if st.button("💰 Predict Price", width="stretch"):
    new_car = pd.DataFrame([row])[data.columns].replace("Unknown", np.nan)
    price = model.predict(new_car)[0]
    st.success(f"### Estimated price: PKR {price:,.0f}")
    st.caption("Based on ads for cars up to 2022, not today's market prices.")
