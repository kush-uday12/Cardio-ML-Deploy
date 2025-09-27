from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd

#load trained model
model_path = 'model.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract data from form
    form_values = request.form.to_dict()
    
    # Convert each value appropriately
    age = int(form_values['age'])
    sex = int(form_values['sex'])
    cp = int(form_values['cp'])
    trestbps = int(form_values['trestbps'])
    chol = int(form_values['chol'])
    fbs = int(form_values['fbs'])
    restecg = int(form_values['restecg'])
    thalach = int(form_values['thalach'])
    exang = int(form_values['exang'])
    oldpeak = float(form_values['oldpeak'])  # <-- float
    slope = int(form_values['slope'])
    ca = int(form_values['ca'])
    thal = int(form_values['thal'])

    # Prepare array for prediction
    final_features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])

    # Make prediction
    prediction = model.predict(final_features)
    output = 'The person does not have any heart disease' if prediction[0]==0 else 'The person has heart disease'

    return render_template('index.html', prediction_text='Prediction: {}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)