import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn
import json
import argparse
import os

STUDENT_NAME = "Aditi Saugat"
ROLL_NO = "2022BCS0200"

os.environ['MLFLOW_TRACKING_URI'] = os.environ.get(
    'MLFLOW_TRACKING_URI',
    'https://dagshub.com/2022bcs0200aditi/2022bcs0200-mlops.mlflow'
)
os.environ['MLFLOW_TRACKING_USERNAME'] = os.environ.get('DAGSHUB_USERNAME', '')
os.environ['MLFLOW_TRACKING_PASSWORD'] = os.environ.get('DAGSHUB_TOKEN', '')

mlflow.set_experiment("2022bcs0200experiment")

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='data/titanic_v1.csv')
parser.add_argument('--model', type=str, default='lr', choices=['lr', 'dt'])
parser.add_argument('--run-name', type=str, default='run')
parser.add_argument('--feature-selection', action='store_true')
parser.add_argument('--max-iter', type=int, default=200)
parser.add_argument('--max-depth', type=int, default=None)
args = parser.parse_args()

df = pd.read_csv(args.data)

# Preprocessing
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], errors='ignore')
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=False)
df = df.dropna()

ALL_FEATURES = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare',
                'Sex_female', 'Sex_male', 'Embarked_C', 'Embarked_Q', 'Embarked_S']
REDUCED_FEATURES = ['Pclass', 'Age', 'Fare', 'Sex_female', 'Sex_male']

features = REDUCED_FEATURES if args.feature_selection else ALL_FEATURES
available = [f for f in features if f in df.columns]
X = df[available]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name=args.run_name):
    if args.model == 'lr':
        model = LogisticRegression(max_iter=args.max_iter, random_state=42)
        model_params = {
            'model_type': 'LogisticRegression',
            'max_iter': args.max_iter
        }
    else:
        model = DecisionTreeClassifier(max_depth=args.max_depth, random_state=42)
        model_params = {
            'model_type': 'DecisionTreeClassifier',
            'max_depth': str(args.max_depth)
        }

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))

    mlflow.log_params({
        **model_params,
        'dataset': args.data,
        'dataset_size': len(df),
        'train_size': len(X_train),
        'feature_selection': str(args.feature_selection),
        'features_used': len(available),
        'roll_no': ROLL_NO,
        'student_name': STUDENT_NAME
    })
    mlflow.log_metrics({'Accuracy': round(accuracy, 4), 'F1_Score': round(f1, 4)})
    mlflow.sklearn.log_model(model, "model")

    print(f"Name       : {STUDENT_NAME}")
    print(f"Roll No    : {ROLL_NO}")
    print(f"Run        : {args.run_name}")
    print(f"Dataset    : {args.data}  ({len(df)} rows)")
    print(f"Model      : {args.model}")
    print(f"Features   : {'reduced' if args.feature_selection else 'all'} ({len(available)} cols)")
    print(f"Accuracy   : {accuracy:.4f}")
    print(f"F1 Score   : {f1:.4f}")

    metrics = {
        'student_name': STUDENT_NAME,
        'roll_no': ROLL_NO,
        'run_name': args.run_name,
        'dataset': args.data,
        'dataset_size': len(df),
        'model': args.model,
        'feature_selection': args.feature_selection,
        'features_used': len(available),
        'Accuracy': round(accuracy, 4),
        'F1_Score': round(f1, 4)
    }
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    mlflow.log_artifact('metrics.json')