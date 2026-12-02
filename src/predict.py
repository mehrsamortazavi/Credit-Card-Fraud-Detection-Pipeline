
import json
import sys
import joblib
import pandas as pd
from pathlib import Path
#load  files
BASE_DIR=Path(__file__).resolve().parent.parent
MODELS_PATH=BASE_DIR / "models"

model=joblib.load(MODELS_PATH / "model.pkl")
scaler=joblib.load(MODELS_PATH / "scaler.pkl")
feature_names=joblib.load(MODELS_PATH / "feature_names.pkl")
threshold=joblib.load(MODELS_PATH / "threshold.pkl")
#Receive json input
#Receive JSON input
if len(sys.argv) > 1:
    input_data = json.loads(sys.argv[1])
else:
    input_data = json.loads(sys.stdin.read())
#Check input features
missing_features=[
    feature for feature in feature_names
    if feature not in input_data
]
if missing_features:
    raise ValueError(f"Missing features: {missing_features}")
#Convert json to 
X = pd.DataFrame([input_data], columns=feature_names)
#Preprocessing
X_scaled = scaler.transform(X)
#Prediction
probability = model.predict_proba(X_scaled)[0][1]
prediction = int(probability >= threshold)

result = {
    "prediction": prediction,
    "class": "Fraud" if prediction == 1 else "Legitimate",
    "fraud_probability": float(probability),
    "threshold": threshold
}
print(json.dumps(result))
