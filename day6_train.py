import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from utils import to_features

df = pd.read_csv("gesture_data.csv")

train_parts, test_parts = [], []
for label, g in df.groupby("label", sort=False):
    n = int(len(g) * 0.8)
    train_parts.append(g.iloc[:n])
    test_parts.append(g.iloc[n:])
train = pd.concat(train_parts)
test = pd.concat(test_parts)

def feats(d):
    X = d.drop(columns=["label"]).values
    return np.array([to_features(r) for r in X])

Xtr, ytr = feats(train), train["label"].values
Xte, yte = feats(test), test["label"].values

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(Xtr, ytr)

pred = model.predict(Xte)
print("V3 DISTANCE FEATURES - samples:", len(df))
print("Accuracy:", accuracy_score(yte, pred))
print(classification_report(yte, pred))
print(confusion_matrix(yte, pred))

final = RandomForestClassifier(n_estimators=200, random_state=42)
final.fit(feats(df), df["label"].values)
joblib.dump(final, "gesture_model.pkl")
print("saved gesture_model.pkl (trained on all data)")
