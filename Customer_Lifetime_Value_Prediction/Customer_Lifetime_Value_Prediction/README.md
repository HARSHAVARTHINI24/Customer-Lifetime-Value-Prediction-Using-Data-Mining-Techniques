# Customer Lifetime Value Prediction Using Data Mining Techniques

A Python machine-learning mini project with a website. It estimates Customer Lifetime Value (CLV) from customer profile, purchase and engagement information.

## Technology stack
Python, Pandas, NumPy, Scikit-learn (Random Forest Regressor), Flask, HTML and CSS.

## Features
- Enter customer details and predict estimated CLV.
- Dataset dashboard with customer count, average/median CLV and spend.
- About page explaining the data mining workflow.
- Model training and evaluation using MAE, RMSE and R-squared.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract this ZIP and open a terminal in the project folder.
3. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\\Scripts\\activate
   ```
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Train the model (creates the dataset if it is missing):
   ```bash
   python model.py
   ```
6. Start the website:
   ```bash
   python app.py
   ```
7. Open http://127.0.0.1:5000

## Project structure
- `app.py` — Flask website and prediction routes.
- `model.py` — synthetic data generation, Random Forest training and evaluation.
- `data/customer_data.csv` — sample dataset (1,200 rows).
- `templates/` — HTML pages.
- `static/style.css` — website styling.
- `requirements.txt` — Python dependencies.

## Dataset fields
age, tenure_months, monthly_spend, purchase_frequency, website_visits_per_month, support_tickets, discount_usage_rate and customer_lifetime_value.

**Dataset note:** The included CSV is synthetic (computer-generated) for learning and demonstration. The target CLV values are generated using an illustrative formula plus noise. This is not a real company's data, and model scores should not be interpreted as real-world predictive accuracy.

## GitHub upload
1. Create a new GitHub repository named `customer-lifetime-value-prediction`.
2. Extract the ZIP and open a terminal inside the extracted folder.
3. Run these commands (replace `YOUR-USERNAME` with your GitHub username):
   ```bash
   git init
   git add .
   git commit -m "Add customer lifetime value prediction project"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/customer-lifetime-value-prediction.git
   git push -u origin main
   ```
Do not upload confidential customer data, credentials or personal information.

## Project workflow
Customer data → Data preparation and feature selection → Train/test split → Random Forest regression → CLV estimate → Dashboard.

## Limitation
This is an academic prototype. Real business CLV modelling needs a properly licensed, anonymized dataset, a defined prediction horizon, careful validation and monitoring.
