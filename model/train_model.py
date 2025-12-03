import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import pickle

print("🔹 Loading dataset...")
df = pd.read_csv(r"C:\Users\neete\Desktop\FD\data\PS_20174392719_1491204439457_log.csv")

print("🔹 Selecting required columns...")
df = df[['type', 'amount', 'oldbalanceOrg', 'oldbalanceDest', 'step', 'isFraud']]

print("🔹 Separating fraud and normal...")
fraud = df[df['isFraud'] == 1]
normal = df[df['isFraud'] == 0]

print(f"🔸 Real Fraud Count: {len(fraud)}")
print(f"🔸 Real Normal Count: {len(normal)}")

print("🔹 Creating balanced dataset...")
normal_sampled = normal.sample(n=len(fraud) * 3, random_state=42)   # 1:3 ratio

df_balanced = pd.concat([fraud, normal_sampled]).sample(frac=1, random_state=42)

print(f"🔹 Balanced Dataset Shape: {df_balanced.shape}")

print("🔹 Encoding 'type' column...")
ohe = OneHotEncoder()
X_type = ohe.fit_transform(df_balanced[['type']]).toarray()

print("🔹 Scaling numeric features...")
numeric = df_balanced[['amount', 'oldbalanceOrg', 'oldbalanceDest', 'step']].values
scaler = StandardScaler()
numeric_scaled = scaler.fit_transform(numeric)

print("🔹 Combining features...")
X = np.hstack((X_type, numeric_scaled))
y = df_balanced['isFraud'].values

print("🔹 Applying SMOTE...")
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

print("🔹 Final Balanced Shape:", X_res.shape)

print("🔹 Train-test split...")
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)

print("🔹 Training enhanced Random Forest model...")
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

print("🔹 Evaluating model...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {acc:.4f}\n")
print(classification_report(y_test, y_pred))

print("🔹 Saving model and preprocessors...")
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoder.pkl", "wb") as f:
    pickle.dump(ohe, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n🎉 DONE! PERFECT MODEL READY!")
