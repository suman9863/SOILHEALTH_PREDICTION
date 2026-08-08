import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------
# Load Dataset
# ---------------------------------
df = pd.read_csv("data_set.csv")

# ---------------------------------
# Encode Categorical Features
# ---------------------------------
soil_encoder = LabelEncoder()
crop_encoder = LabelEncoder()

df["Soil_Type"] = soil_encoder.fit_transform(df["Soil_Type"])
df["Crop_Type"] = crop_encoder.fit_transform(df["Crop_Type"])

# ---------------------------------
# Features
# ---------------------------------
X = df[
    [
        "Temperature",
        "Humidity",
        "Moisture",
        "Soil_pH",
        "Electrical_Conductivity",
        "Organic_Carbon",
        "Nitrogen",
        "Phosphorus",
        "Potassium",
        "Sulfur",
        "Zinc",
        "Iron",
        "Soil_Type",
        "Crop_Type",
    ]
]

# ====================================================
# Soil Health Model
# ====================================================

health_encoder = LabelEncoder()
y_health = health_encoder.fit_transform(df["Soil_Health_Category"])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_health,
    test_size=0.2,
    random_state=42
)

health_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

health_model.fit(X_train, y_train)

pred = health_model.predict(X_test)

print("\nSoil Health Accuracy")
print(accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# ====================================================
# Fertilizer Model
# ====================================================

fert_encoder = LabelEncoder()
y_fert = fert_encoder.fit_transform(df["Recommended_Fertilizer"])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_fert,
    test_size=0.2,
    random_state=42
)

fert_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

fert_model.fit(X_train, y_train)

pred = fert_model.predict(X_test)

print("\nFertilizer Accuracy")
print(accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# ---------------------------------
# Save Models
# ---------------------------------

joblib.dump(health_model, "soil_health_model.pkl")
joblib.dump(fert_model, "fertilizer_model.pkl")

joblib.dump(soil_encoder, "soil_encoder.pkl")
joblib.dump(crop_encoder, "crop_encoder.pkl")

joblib.dump(health_encoder, "health_encoder.pkl")
joblib.dump(fert_encoder, "fert_encoder.pkl")

print("\nModels Saved Successfully")