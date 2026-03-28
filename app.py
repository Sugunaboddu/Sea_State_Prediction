from flask import Flask, request, render_template
from src.prediction.predict_sea_state import predict_wave_height

app = Flask(__name__)


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():

    # Get latitude and longitude from form
    lat = float(request.form["latitude"])
    lon = float(request.form["longitude"])

    # Call ML model
    wave_height = predict_wave_height(lat, lon)

    # Sea State Classification
    if wave_height < 1:
        sea_state = "Calm"
        risk_level = "Low Risk"
        suggestion = "Safe for naval operations."

    elif wave_height < 3:
        sea_state = "Moderate"
        risk_level = "Medium Risk"
        suggestion = "Caution advised for small vessels."

    else:
        sea_state = "Rough"
        risk_level = "High Risk"
        suggestion = "Avoid naval operations due to high waves."

    # Return results to webpage
    return render_template(
        "index.html",
        wave_height=round(wave_height, 2),
        sea_state=sea_state,
        risk_level=risk_level,
        suggestion=suggestion
    )


if __name__ == "__main__":
    app.run(debug=True)