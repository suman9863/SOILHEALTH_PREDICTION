import joblib
import pandas as pd

health_model = joblib.load("soil_health_model.pkl")
fert_model = joblib.load("fertilizer_model.pkl")

soil_encoder = joblib.load("soil_encoder.pkl")
crop_encoder = joblib.load("crop_encoder.pkl")

health_encoder = joblib.load("health_encoder.pkl")
fert_encoder = joblib.load("fert_encoder.pkl")

sample = pd.DataFrame([{
    "Temperature":30,
    "Humidity":70,
    "Moisture":45,
    "Soil_pH":6.8,
    "Electrical_Conductivity":0.8,
    "Organic_Carbon":0.9,
    "Nitrogen":70,
    "Phosphorus":35,
    "Potassium":40,
    "Sulfur":15,
    "Zinc":1.2,
    "Iron":5.0,
    "Soil_Type":soil_encoder.transform(["Loamy"])[0],
    "Crop_Type":crop_encoder.transform(["Rice"])[0]
}])

health = health_model.predict(sample)
fert = fert_model.predict(sample)

print("Soil Health :",
      health_encoder.inverse_transform(health)[0])

print("Recommended Fertilizer :",
      fert_encoder.inverse_transform(fert)[0])