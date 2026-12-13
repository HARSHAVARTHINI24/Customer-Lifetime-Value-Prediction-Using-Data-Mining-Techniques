from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parent
DATA_PATH, MODEL_PATH = BASE/"data/customer_data.csv", BASE/"clv_model.joblib"
FEATURES = ["age","tenure_months","monthly_spend","purchase_frequency","website_visits_per_month","support_tickets","discount_usage_rate"]

def generate_sample_data(n=1200, random_state=42):
    rng=np.random.default_rng(random_state)
    age=rng.integers(18,71,n); tenure=rng.integers(1,97,n)
    spend=rng.uniform(250,12000,n); freq=rng.integers(1,31,n)
    visits=rng.integers(1,61,n); tickets=rng.poisson(1.4,n); discount=rng.uniform(0,1,n)
    clv=spend*np.minimum(tenure,60)*(0.65+np.minimum(tenure,72)/100)*(0.85+np.minimum(freq,20)/100)*(1-np.minimum(tickets,10)*0.018)*(1-discount*0.10)
    clv=np.maximum(clv+rng.normal(0,9000,n),500)
    df=pd.DataFrame({"age":age,"tenure_months":tenure,"monthly_spend":spend.round(2),"purchase_frequency":freq,"website_visits_per_month":visits,"support_tickets":tickets,"discount_usage_rate":discount.round(3),"customer_lifetime_value":clv.round(2)})
    DATA_PATH.parent.mkdir(exist_ok=True); df.to_csv(DATA_PATH,index=False); return df

def train_model():
    df=pd.read_csv(DATA_PATH) if DATA_PATH.exists() else generate_sample_data()
    X=df[FEATURES]; y=df.customer_lifetime_value
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    model=RandomForestRegressor(n_estimators=180,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1)
    model.fit(X_train,y_train); pred=model.predict(X_test)
    metrics={"MAE":mean_absolute_error(y_test,pred),"RMSE":np.sqrt(mean_squared_error(y_test,pred)),"R2":r2_score(y_test,pred)}
    joblib.dump(model,MODEL_PATH); return metrics

if __name__=="__main__": print("Model evaluation:",train_model())
