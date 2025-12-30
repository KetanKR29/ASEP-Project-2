from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        step = float(request.form["step"])
        amount = float(request.form["amount"])
        oldbalanceOrg = float(request.form["oldbalanceOrg"])
        newbalanceOrig = float(request.form["newbalanceOrig"])
        oldbalanceDest = float(request.form["oldbalanceDest"])
        newbalanceDest = float(request.form["newbalanceDest"])

        type_map = {
            "PAYMENT": 0,
            "TRANSFER": 1,
            "CASH_OUT": 2,
            "DEBIT": 3
        }
        tx_type = type_map[request.form["type"]]

        features = np.array([[step, tx_type, amount,
                              oldbalanceOrg, newbalanceOrig,
                              oldbalanceDest, newbalanceDest]])

        prob = model.predict_proba(features)[0][1]

        result = "Fraudulent Transaction 🚨" if prob > 0.5 else "Legitimate Transaction ✅"

        return render_template(
            "result.html",
            prediction=result,
            probability=round(prob * 100, 2)
        )

    except Exception as e:
        return render_template("result.html", prediction="Error", probability=str(e))


if __name__ == "__main__":
    app.run(debug=True)
