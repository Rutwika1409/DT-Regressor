import streamlit as st
import pandas as pd
import joblib

pre_model = joblib.load(
    'models/pre_pruning_model.pkl'
)

post_model = joblib.load(
    'models/post_pruning_model.pkl'
)

features = joblib.load(
    'models/features.pkl'
)

st.set_page_config(
    page_title='Diabetes Prediction',
    layout='centered'
)

st.title('Diabetes Prediction')

st.write('Decision Tree Classifier')

pregnancies = st.slider(
    'Pregnancies',
    0,
    20,
    2
)

glucose = st.slider(
    'Glucose',
    0,
    200,
    120
)

blood_pressure = st.slider(
    'Blood Pressure',
    0,
    140,
    70
)

skin_thickness = st.slider(
    'Skin Thickness',
    0,
    100,
    20
)

insulin = st.slider(
    'Insulin',
    0,
    900,
    80
)

bmi = st.slider(
    'BMI',
    0.0,
    70.0,
    25.0
)

diabetes_pedigree = st.slider(
    'Diabetes Pedigree Function',
    0.0,
    3.0,
    0.5
)

age = st.slider(
    'Age',
    1,
    100,
    30
)

model_option = st.radio(
    'Choose Model',
    (
        'Pre Pruning',
        'Post Pruning'
    )
)

input_data = pd.DataFrame([[
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree,
    age
]], columns=features)

if st.button('Predict'):

    if model_option == 'Pre Pruning':
        model = pre_model
    else:
        model = post_model

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.error('Diabetic')
    else:
        st.success('Non Diabetic')

    st.subheader('Prediction Probability')

    st.write(
        f'Non Diabetic : {probability[0] * 100:.2f}%'
    )

    st.write(
        f'Diabetic : {probability[1] * 100:.2f}%'
    )