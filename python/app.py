import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")

st.markdown("<h1 style='text-align: center;'>🚗 Car Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Find the estimated listing price of a used car in Pakistan.</p>", unsafe_allow_html=True)
st.divider()

@st.cache_resource
def load():
    return joblib.load("../models/car_price_model.pkl")

saved = load()
model, data = saved["model"], saved["data"]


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
    row["fuel_type"] = st.radio("Fuel", [f for f in options(similar, "fuel_type") if f != "Unknown"] or ["Unknown"], horizontal=True)
    row["assembly_type"] = st.radio("Assembly", options(similar, "assembly_type"), horizontal=True,
                                    format_func=lambda v: "Local" if v == "Unknown" else v)

st.subheader("📍 Location")
city_col, reg_col = st.columns(2, gap="large")
row["city"] = city_col.selectbox("City", options(data, "city"))
row["registration_location"] = reg_col.selectbox("Registered in", options(data, "registration_location"))
st.divider()

st.markdown("""<style>
.stButton button {height: 70px;}
.stButton button p {font-size: 26px; font-weight: bold;}
</style>""", unsafe_allow_html=True)

if st.button("💰 Predict Price", width="stretch"):
    new_car = pd.DataFrame([row])[data.columns].replace("Unknown", np.nan)
    price = model.predict(new_car)[0]
    st.success(f"### Estimated price: PKR {price:,.0f}")
    st.caption("Based on ads for cars up to 2022, not today's market prices.")