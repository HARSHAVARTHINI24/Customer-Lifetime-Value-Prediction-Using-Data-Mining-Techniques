from pathlib import Path
import joblib, pandas as pd
from flask import Flask, render_template, request, flash
from model import train_model, DATA_PATH, MODEL_PATH, generate_sample_data

app = Flask(__name__)
app.secret_key = "change-this-secret-key"
FEATURES = ["age","tenure_months","monthly_spend","purchase_frequency","website_visits_per_month","support_tickets","discount_usage_rate"]

def get_model():
    if not DATA_PATH.exists(): generate_sample_data()
    if not MODEL_PATH.exists(): train_model()
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET","POST"])
def index():
    prediction, submitted = None, {}
    if request.method == "POST":
        try:
            submitted = {k: float(request.form[k]) for k in FEATURES}
            limits = {"age":(18,100),"tenure_months":(0,240),"monthly_spend":(0,100000),"purchase_frequency":(0,100),"website_visits_per_month":(0,500),"support_tickets":(0,100),"discount_usage_rate":(0,1)}
            for key,(low,high) in limits.items():
                if not low <= submitted[key] <= high: raise ValueError(f"{key.replace('_',' ').title()} must be between {low} and {high}.")
            prediction = max(0, float(get_model().predict(pd.DataFrame([submitted], columns=FEATURES))[0]))
        except ValueError as e: flash(str(e), "error")
        except Exception: flash("Prediction failed. Check the setup and try again.", "error")
    return render_template("index.html", prediction=prediction, submitted=submitted)

@app.route("/dashboard")
def dashboard():
    if not DATA_PATH.exists(): generate_sample_data()
    df = pd.read_csv(DATA_PATH)
    summary = {"customers":len(df),"average_clv":df.customer_lifetime_value.mean(),"median_clv":df.customer_lifetime_value.median(),"average_spend":df.monthly_spend.mean()}
    bins = pd.cut(df.customer_lifetime_value, bins=5)
    counts = df.assign(group=bins.astype(str)).groupby("group", observed=False).size()
    return render_template("dashboard.html", summary=summary, labels=list(counts.index), values=list(counts.values))

@app.route("/about")
def about(): return render_template("about.html")

if __name__ == "__main__":
    get_model()
    app.run(debug=True)
