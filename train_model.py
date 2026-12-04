"""Recreate the Assignment 1 best model artifacts for the API."""
from pathlib import Path
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
DATA = Path.home() / "workspace" / "user" / "files" / "synthetic_diabetes.csv"
OUT = ROOT / "artifacts"
TARGET = "diabetes"

def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_res, y_res)
    joblib.dump(model, OUT / "random_forest.joblib")
    joblib.dump(scaler, OUT / "minmax_scaler.joblib")
    print("Saved Random Forest model and Min-Max scaler to artifacts/")

if __name__ == "__main__":
    main()
