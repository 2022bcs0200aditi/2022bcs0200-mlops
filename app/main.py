from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import os

app = FastAPI(title="Titanic Survival Predictor - 2022BCS0200 - Aditi Saugat")

STUDENT_NAME = "Aditi Saugat"
ROLL_NO = "2022BCS0200"

model = None
FEATURE_COLS = []


@app.on_event("startup")
def load_model():
    global model, FEATURE_COLS
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(BASE_DIR, "data", "titanic_v2.csv")

    df = pd.read_csv(data_path)
    df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], errors='ignore')
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=False)
    df = df.dropna()

    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    FEATURE_COLS = list(X.columns)


class PassengerFeatures(BaseModel):
    Pclass: int = 3
    Age: float = 29.0
    SibSp: int = 0
    Parch: int = 0
    Fare: float = 13.0
    Sex: str = "female"
    Embarked: str = "S"


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "student_name": STUDENT_NAME,
        "roll_no": ROLL_NO
    }


@app.post("/predict")
def predict(passenger: PassengerFeatures):
    input_df = pd.DataFrame([passenger.dict()])
    input_df = pd.get_dummies(input_df, columns=['Sex', 'Embarked'], drop_first=False)
    input_aligned = input_df.reindex(columns=FEATURE_COLS, fill_value=0)
    prediction = int(model.predict(input_aligned)[0])
    result = "Survived" if prediction == 1 else "Did not survive"
    return {
        "prediction": prediction,
        "result": result,
        "student_name": STUDENT_NAME,
        "roll_no": ROLL_NO
    }