from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and preprocessing objects
model = joblib.load('rf_model.pkl')
preprocessor = joblib.load('preprocessor.pkl')
label_encoders = preprocessor['label_encoders']
scaler = preprocessor['scaler']

@app.route('/')
def home():
    states = label_encoders['STATE'].classes_
    districts = label_encoders['District Name'].classes_
    markets = label_encoders['Market Name'].classes_
    commodities = label_encoders['Commodity'].classes_
    varieties = label_encoders['Variety'].classes_
    grades = label_encoders['Grade'].classes_
    return render_template(
        'index.html',
        states=states,
        districts=districts,
        markets=markets,
        commodities=commodities,
        varieties=varieties,
        grades=grades
    )

@app.route('/predict', methods=['POST'])
def predict():
    def encode_or_default(val, col):
        le = label_encoders[col]
        try:
            return le.transform([val])[0]
        except:
            return -1

    # Collect and encode input data
    data = {
        'STATE': encode_or_default(request.form['STATE'], 'STATE'),
        'District Name': encode_or_default(request.form['District Name'], 'District Name'),
        'Market Name': encode_or_default(request.form['Market Name'], 'Market Name'),
        'Commodity': encode_or_default(request.form['Commodity'], 'Commodity'),
        'Variety': encode_or_default(request.form['Variety'], 'Variety'),
        'Grade': encode_or_default(request.form['Grade'], 'Grade'),
        'Year': int(request.form['Year']),
        'Month': int(request.form['Month']),
        'Min_Price': float(request.form['Min_Price']),
        'Max_Price': float(request.form['Max_Price'])
    }

    # Scale prices
    scaled = scaler.transform([[data['Min_Price'], data['Max_Price']]])[0]
    data['Min_Price'], data['Max_Price'] = scaled[0], scaled[1]

    # Create input DataFrame
    feature_order = [
        'STATE', 'District Name', 'Market Name', 'Commodity',
        'Variety', 'Grade', 'Min_Price', 'Max_Price', 'Year', 'Month'
    ]
    input_df = pd.DataFrame([[data[col] for col in feature_order]], columns=feature_order)

    # Make prediction
    prediction = model.predict(input_df)[0]
    prediction = round(prediction, 2)

    # Construct date string from user input: YYYY-MM-01
    year = data['Year']
    month = data['Month']
    pred_date = f"{year}-{month:02d}-01"

    # Send commodity name and prediction date for dynamic image and display
    commodity_name = request.form['Commodity']
    return render_template('result.html',
                           commodity=commodity_name,
                           prediction=prediction,
                           date=pred_date
    )

if __name__ == '__main__':
    app.run(debug=True)
