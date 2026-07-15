import streamlit as st
import joblib
import numpy as np
import pandas as pd

model = joblib.load('house_price_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.set_page_config(page_title='Advanced House Price Predictor' , layout='wide')
st.title('Advanced House Price Predictor')
st.markdown("Enter the detailed property specifications below for a highly accurate AI valuation.")

col1 , col2 , col3 = st.columns(3 , border=True)

with col1:
    st.subheader('Size & Location')
    neighborhood = st.selectbox("Neighborhood" , ['CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel', 'Somerst', 'NWAmes', 'OldTown', 'BrkSide', 'Sawyer', 'NridgHt', 'NAmes'])
    lot_area = st.number_input("Lot Area (sq ft)" , min_value=500 , max_value=50000 , value=7000 , step=250)
    total_sf = st.number_input("Total Area (Basement + 1st + 2nd)" , min_value=500 , max_value=10000 , value= 2500 , step=100)
    gr_liv_area = st.number_input("Above Ground Living Area" , min_value=500 , max_value=5000 , value=1500 , step=100)

with col2:
    st.subheader('Quality & Age')
    overall_qual = st.slider("Overall Quality (1-10)" , min_value=1 , max_value=10 , value=5)
    year_built = st.number_input("Year Built" , min_value=1880 , max_value=2026 , value=2026 , step=1)
    exter_qual = st.selectbox("Exterior Quality", ['Ex', 'Gd', 'TA', 'Fa', 'Po'])
    kitchen_qual = st.selectbox("Kitchen Quality", ['Ex', 'Gd', 'TA', 'Fa', 'Po'])

with col3:
    st.subheader('Amenities')
    total_bath = st.number_input("Total Bathrooms", min_value=1.0, max_value=6.0, value=2.0, step=1.0)
    garage_cars = st.slider("Garage Capacity (Cars)", min_value=0, max_value=6, value=2)
    fireplaces = st.slider("Number of Fireplaces", min_value=0, max_value=3, value=0)
    bsmt_qual = st.selectbox("Basement Quality", ['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'],index=5)

st.markdown('---')
if st.button("Predict Price..." ,width='stretch'):

    input = pd.DataFrame(columns=model_columns)
    input.loc[0] = np.nan

    input['Neighborhood'] = neighborhood
    input['LotArea'] = lot_area
    input['TotalSF'] = total_sf
    input['GrLivArea'] = gr_liv_area

    input['OverallQual'] = overall_qual
    input['YearBuilt'] = year_built
    input['ExterQual'] = exter_qual
    input['KitchenQual'] = kitchen_qual

    input['TotalBath'] = total_bath
    input['GarageCars'] = garage_cars
    input['Fireplaces'] = fireplaces
    input['BsmtQual'] = bsmt_qual

    predicted_price = model.predict(input)[0]

    st.success(f"Estimated House Price: ${predicted_price:,.2f}")
