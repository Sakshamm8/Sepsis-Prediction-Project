# Step 2: Preprocessing + Baseline Model
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv("Dataset.csv")

# 1) Define target and features
target = "SepsisLabel"   # <-- change if your dataset has a different target column
X = df.drop(columns=[target])
y = df[target]

# Drop non-numeric columns (IDs, timestamps if any)
X = X.select_dtypes(include=[np.number])

# Handle missing values (median imputation)
X = X.fillna(X.median())

print("Final shape of features:", X.shape)

# 2) Train-test split (stratify to keep class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3) Train baseline Random Forest
rf = RandomForestClassifier(
    n_estimators=200,   # number of trees
    max_depth=None,     # let trees grow fully
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"  # helps with imbalance
)
rf.fit(X_train, y_train)

# 4) Predictions
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]

# 5) Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

roc_auc = roc_auc_score(y_test, y_prob)
print("\nROC-AUC:", roc_auc)

# Threshold adjustment block (add this after your RF evaluation)
threshold = 0.2   # try 0.2 first, you can experiment

y_pred_thresh = (y_prob >= threshold).astype(int)

print(f"\nClassification Report (threshold={threshold}):")
print(classification_report(y_test, y_pred_thresh))

cm = confusion_matrix(y_test, y_pred_thresh)
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (threshold={threshold})")
plt.show()

