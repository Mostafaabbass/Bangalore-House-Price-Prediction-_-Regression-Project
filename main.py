import pandas as pd
import pickle
from flask import Flask, render_template, request
import numpy as np

app= Flask(__name__)
data = pd.read_csv("Cleaned_data.csv")
pipe = pickle.load(open("RigeModel.pkl",'rb'))

@app.route('/')
def index():
    locations = sorted(data['location'].unique())
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    # 1. استقبال البيانات كنصوص أولاً
    location = request.form.get('location')
    bhk_str = request.form.get('bhk')
    bath_str = request.form.get('bath')
    sqft_str = request.form.get('sqft')

    # 2. طباعة البيانات للتأكد من وصولها (Debug)
    print(f"Received: loc={location}, bhk={bhk_str}, bath={bath_str}, sqft={sqft_str}")

    # 3. التأكد من عدم وجود قيم فارغة قبل التحويل
    if not bhk_str or not bath_str or not sqft_str:
        return "Error: Please fill all fields!"

    # 4. التحويل الآمن
    try:
        bhk = float(bhk_str)
        bath = float(bath_str)
        sqft = float(sqft_str)
    except ValueError:
        return "Error: Please enter valid numbers!"

    # 5. التوقع
    input_df = pd.DataFrame([[location, sqft, bath, bhk]], columns=['location', 'total_sqft', 'bath', 'BHK'])
    prediction = pipe.predict(input_df)[0] * 1e5

    return str(np.round(prediction, 2))

if __name__ == "__main__": 
    app.run(debug=True, port=5001)
