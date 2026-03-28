import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import joblib
import numpy as np
from api.read_features import get_features


def predict_wave_height(lat, lon):

    # Get ocean features
    uo, vo, sst, mwp, mwd, wind_speed = get_features(lat, lon)

    # Load ML model
    model_path = os.path.join(os.path.dirname(__file__), "../../results/models/random_forest.pkl")
    model = joblib.load(model_path)

    # Prepare features
    features = np.array([[lat, lon, uo, vo, sst, 101325, mwp, mwd, wind_speed]])

    # Predict wave height
    prediction = model.predict(features)

    return prediction[0]


if __name__ == "__main__":
    lat = 15
    lon = 85

    result = predict_wave_height(lat, lon)
    print("Predicted Wave Height:", result)