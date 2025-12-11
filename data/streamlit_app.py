# streamlit_app.py - simple Streamlit UI to load saved pipelines and predict
import streamlit as st
import joblib
import pandas as pd
import mlflow

st.set_page_config(page_title='Real Estate Investment Advisor', layout='wide')
st.title('Real Estate Investment Advisor (Demo)')



# Connect Streamlit to your MLflow Tracking Server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

@st.cache_resource
def load_pipelines():
    # Load Production stage models from MLflow Model Registry
    clf = mlflow.pyfunc.load_model("models:/RealEstateClassifier/Production")
    reg = mlflow.pyfunc.load_model("models:/RealEstateRegressor/Production")
    return clf, reg

clf, reg = load_pipelines()

with st.form('input_form'):
    city = st.text_input('City', value='Unknown')
    property_type = st.text_input('Property Type', value='Apartment')
    bhk = st.number_input('BHK', min_value=1, max_value=10, value=2)
    size = st.number_input('Size (SqFt)', min_value=100, max_value=10000, value=800)
    price = st.number_input('Current Price (Lakhs)', min_value=1.0, value=50.0)
    furnished = st.selectbox('Furnished', ['Unfurnished','Semi','Fully'])
    nearby_schools = st.number_input('Nearby Schools (count)', min_value=0, value=1)
    nearby_hospitals = st.number_input('Nearby Hospitals (count)', min_value=0, value=1)
    amenities_count = st.number_input('Amenities count', min_value=0, value=2)
    parking = st.number_input('Parking spots', min_value=0, value=1)
    submit = st.form_submit_button('Evaluate')

if submit:
    row = pd.DataFrame([{
        'City': city, 'Property_Type': property_type, 'BHK': bhk, 'Size_in_SqFt': size,
        'Price_per_SqFt': price*100000/size if size>0 else 0,
        'amenities_count': amenities_count, 'school_hospital_score': nearby_schools+nearby_hospitals,
        'is_furnished': 1 if furnished.lower().startswith('f') else 0, 'has_parking': 1 if parking>0 else 0,
        'is_ready_to_move': 1
    }])
    invest_prob = clf.predict_proba(row)[:,1][0] if hasattr(clf, 'predict_proba') else None
    invest_pred = clf.predict(row)[0]
    future_price = reg.predict(row)[0]
    st.metric('Good Investment?', 'Yes' if invest_pred==1 else 'No', delta=f'{invest_prob:.2f}' if invest_prob is not None else 'N/A')
    st.metric('Estimated Price after 5 years (Lakhs)', f'{future_price:.2f}')
    st.write('Input row:')
    st.dataframe(row.T)
