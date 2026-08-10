import pickle
from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# Create Flask application
application = Flask(__name__)
app = application


# Load trained Ridge Regression model
ridge_model = pickle.load(
    open('models/ridge.pkl', 'rb')
)


# Load trained StandardScaler
standard_scaler = pickle.load(
    open('models/scaler.pkl', 'rb')
)


# Home page
@app.route("/")
def index():
    return render_template("index.html")


# Prediction page
@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():

    if request.method == "POST":

        # Get input values from HTML form
        Temperature = float(request.form.get("Temperature"))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))

        # Create DataFrame
        new_data = pd.DataFrame([{
            "Temperature": Temperature,
            "RH": RH,
            "Ws": Ws,
            "Rain": Rain,
            "FFMC": FFMC,
            "DMC": DMC,
            "ISI": ISI,
            "Classes": Classes,
            "Region": Region
        }])

        # Scale input data
        new_data_scaled = standard_scaler.transform(new_data)

        # Make prediction
        result = ridge_model.predict(new_data_scaled)

        # Print prediction in terminal
        print("Prediction:", result[0])

        # Send prediction to HTML
        return render_template(
            "home.html",
            result=round(float(result[0]), 2)
        )

    else:
        return render_template(
            "home.html",
            result=None
        )


# Run Flask application
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        debug=True
    )