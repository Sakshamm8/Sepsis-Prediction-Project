# Step 4: Train XGBoost Model for Sepsis Prediction
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("Dataset.csv")
target = "SepsisLabel"   # adjust if needed
X = df.drop(columns=[target])
y = df[target]

# Keep only numeric columns
X = X.select_dtypes(include=[float, int])

# Fill missing values with median
X = X.fillna(X.median())

# 3️ Train-test split (stratified to preserve class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4️ Compute scale_pos_weight for imbalance
# formula: number of negative samples / number of positive samples
neg, pos = y_train.value_counts()
scale_pos_weight = neg / pos
print(f"Scale_pos_weight for XGBoost: {scale_pos_weight:.2f}")

# 5️ Create XGBoost classifier
xgb_clf = xgb.XGBClassifier(
    n_estimators=300,       # number of trees
    max_depth=6,            # max tree depth
    learning_rate=0.1,      # step size shrinkage
    subsample=0.8,          # row subsample
    colsample_bytree=0.8,   # column subsample
    scale_pos_weight=scale_pos_weight,  # handle class imbalance
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# 6️ Train the model
xgb_clf.fit(X_train, y_train)

# 7️ Make predictions (probabilities)
y_prob = xgb_clf.predict_proba(X_test)[:,1]

# Optional: adjust threshold
threshold = 0.2
y_pred = (y_prob >= threshold).astype(int)

# 8️ Evaluate performance
print("\nClassification Report (XGBoost, threshold=0.2):")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (XGBoost, threshold={threshold})")
plt.show()

# ROC-AUC
roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC: {roc_auc:.3f}")

# 9️ Feature importance (basic)
importances = xgb_clf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(10)
print("\nTop 10 features by importance:")
print(feat_imp)

# Optional: bar plot of feature importance
plt.figure(figsize=(8,5))
sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="viridis")
plt.title("Top 10 Features (XGBoost)")
plt.tight_layout()
plt.show()

# Step 5: SHAP Explainability for XGBoost
import shap

# 1️ Create SHAP explainer
explainer = shap.TreeExplainer(xgb_clf)
shap_values = explainer.shap_values(X_test)

# 2️ Global feature importance
shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=10)

# 3️ Detailed summary (distribution of impact)
shap.summary_plot(shap_values, X_test, max_display=10)

# 4️ Patient-level explanation (pick one patient, e.g., index 0)
patient_idx = 0 
shap.initjs()
shap.force_plot(explainer.expected_value, shap_values[patient_idx,:], X_test.iloc[patient_idx,:])

import pickle

with open("xgb_model.pkl", "wb") as f:
    pickle.dump((xgb_clf, list(X.columns)), f)
