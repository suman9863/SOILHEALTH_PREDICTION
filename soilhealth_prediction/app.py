from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# -------------------------------------------------------
# Load Models
# -------------------------------------------------------

health_model = joblib.load("soil_health_model.pkl")
fert_model = joblib.load("fertilizer_model.pkl")

soil_encoder = joblib.load("soil_encoder.pkl")
crop_encoder = joblib.load("crop_encoder.pkl")

health_encoder = joblib.load("health_encoder.pkl")
fert_encoder = joblib.load("fert_encoder.pkl")

# -------------------------------------------------------
# Home
# -------------------------------------------------------

@app.route("/")
def home():
    return render_template(
        "index.html",
        soil_types=list(soil_encoder.classes_),
        crop_types=list(crop_encoder.classes_),
        result=None
    )

# -------------------------------------------------------
# Prediction
# -------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        moisture = float(request.form["moisture"])
        soil_ph = float(request.form["soil_ph"])
        ec = float(request.form["ec"])
        organic_carbon = float(request.form["organic_carbon"])

        nitrogen = float(request.form["nitrogen"])
        phosphorus = float(request.form["phosphorus"])
        potassium = float(request.form["potassium"])
        sulfur = float(request.form["sulfur"])
        zinc = float(request.form["zinc"])
        iron = float(request.form["iron"])

        soil_type = request.form["soil_type"]
        crop_type = request.form["crop_type"]

        soil_encoded = soil_encoder.transform([soil_type])[0]
        crop_encoded = crop_encoder.transform([crop_type])[0]

        input_data = pd.DataFrame([{

            "Temperature": temperature,
            "Humidity": humidity,
            "Moisture": moisture,
            "Soil_pH": soil_ph,
            "Electrical_Conductivity": ec,
            "Organic_Carbon": organic_carbon,
            "Nitrogen": nitrogen,
            "Phosphorus": phosphorus,
            "Potassium": potassium,
            "Sulfur": sulfur,
            "Zinc": zinc,
            "Iron": iron,
            "Soil_Type": soil_encoded,
            "Crop_Type": crop_encoded

        }])

        health_prediction = health_model.predict(input_data)
        fertilizer_prediction = fert_model.predict(input_data)

        health_result = health_encoder.inverse_transform(
            health_prediction
        )[0]

        fertilizer_result = fert_encoder.inverse_transform(
            fertilizer_prediction
        )[0]

        # ---------------------------------------------------

        score = round(float(health_model.predict_proba(input_data).max()) * 100, 2)

        if score >= 90:
            color = "success"

        elif score >= 75:
            color = "primary"

        elif score >= 60:
            color = "warning"

        else:
            color = "danger"

        recommendation = ""

        if fertilizer_result == "Urea":
            recommendation = "Nitrogen is low. Apply Urea in recommended dosage."

        elif fertilizer_result == "DAP":
            recommendation = "Phosphorus deficiency detected."

        elif fertilizer_result == "MOP":
            recommendation = "Potassium deficiency detected."

        elif fertilizer_result == "Compost":
            recommendation = "Organic Carbon is low. Add Compost."

        elif fertilizer_result == "Vermicompost":
            recommendation = "Improve soil fertility using Vermicompost."

        else:
            recommendation = "Apply fertilizer according to agricultural guidelines."

        result = {

            "soil_health": health_result,
            "fertilizer": fertilizer_result,
            "confidence": score,
            "color": color,
            "recommendation": recommendation

        }

        return render_template(

            "index.html",
            soil_types=list(soil_encoder.classes_),
            crop_types=list(crop_encoder.classes_),
            result=result

        )

    except Exception as e:

        return render_template(

            "index.html",
            soil_types=list(soil_encoder.classes_),
            crop_types=list(crop_encoder.classes_),
            error=str(e),
            result=None

        )


# -------------------------------------------------------
# Run
# -------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)