import streamlit as st, pandas as pd, numpy as np, joblib
from preprocess import transform

@st.cache_resource
def load():
    return joblib.load("house_model.joblib")

b = load()
st.title("Ames House Price Predictor")

c1, c2 = st.columns(2)
qual   = c1.slider("Overall quality (1-10)", 1, 10, 6)
area   = c1.number_input("Living area (sq ft)", 400, 6000, 1500)
bsmt   = c1.number_input("Basement area (sq ft)", 0, 4000, 1000)
floor1 = c1.number_input("1st floor (sq ft)", 300, 4000, 1000)
floor2 = c1.number_input("2nd floor (sq ft)", 0, 3000, 500)
lot    = c1.number_input("Lot area (sq ft)", 1000, 100000, 9000)
year   = c2.number_input("Year built", 1870, 2010, 1990)
remod  = c2.number_input("Year remodeled", 1950, 2010, 2000)
cars   = c2.slider("Garage capacity (cars)", 0, 4, 2)
full   = c2.slider("Full baths", 0, 4, 2)
half   = c2.slider("Half baths", 0, 2, 1)
nb     = c2.selectbox("Neighborhood", b["neighborhoods"])
kitchen = c2.selectbox("Kitchen quality", ["Ex", "Gd", "TA", "Fa"], index=2)

if st.button("Predict price"):
    row = dict(b["defaults"])
    row.update({"OverallQual": qual, "GrLivArea": area, "TotalBsmtSF": bsmt,
                "1stFlrSF": floor1, "2ndFlrSF": floor2, "LotArea": lot,
                "YearBuilt": year, "YearRemodAdd": remod,
                "GarageCars": cars, "GarageArea": cars * 250,
                "FullBath": full, "HalfBath": half,
                "Neighborhood": nb, "KitchenQual": kitchen})
    X = transform(pd.DataFrame([row]), b["stats"], b["columns"])
    p = 0.5 * b["ridge"].predict(X) + 0.5 * b["xgb"].predict(X)
    st.success(f"Estimated price: ${np.expm1(p[0]):,.0f}")
    st.caption("Based on Ames, Iowa sales from 2006-2010.")
