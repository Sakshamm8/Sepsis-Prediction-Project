# Step 1: Load & Explore (EDA)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# If running in Jupyter, uncomment:
# %matplotlib inline

# 1) load CSV - change path if needed
path = "Dataset.csv"  
assert os.path.exists(path), f"File not found: {path}"
df = pd.read_csv(path)
print("Loaded:", path, "shape:", df.shape)
print()

# 2) show columns and a quick head
print("Columns:")
print(df.columns.tolist())
print()
print("First 5 rows:")
print(df.head())
print()

# 3) detect target column (common names) - fallback to manual
target_candidates = [c for c in df.columns if 'sepsis' in c.lower()]
if target_candidates:
    target = target_candidates[0]
else:
    # attempt other common names, else ask user to set
    for cand in ['label', 'target', 'sepsislabel', 'sepsis_label']:
        if cand in [c.lower() for c in df.columns]:
            target = [c for c in df.columns if c.lower()==cand][0]
            break
    else:
        target = None

if target is None:
    print("WARNING: Could not auto-detect target column (containing 'sepsis').")
    print("Please set target = '<your target column name>' and re-run.")
else:
    print("Using target column:", target)
    print(df[target].value_counts(dropna=False))
print()

# 4) missing values summary
missing = df.isnull().sum().sort_values(ascending=False)
missing_pct = 100 * missing / len(df)
missing_df = pd.concat([missing, missing_pct], axis=1, keys=['n_missing','pct_missing'])
print("Top missing-value columns:")
print(missing_df.head(20))
print()

# 5) numeric columns selection (exclude obvious id/time columns)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target in numeric_cols:
    numeric_cols = [c for c in numeric_cols if c != target]
numeric_cols = [c for c in numeric_cols if 'id' not in c.lower() and 'time' not in c.lower()]
print("Numeric columns detected (sample):", numeric_cols[:30])
print()

# 6) basic stats
print("Descriptive stats (numeric):")
print(df[numeric_cols].describe().T)
print()

# 7) class balance
if target:
    print("Class balance (fraction):")
    print(df[target].value_counts(normalize=True))
    print()

# 8) choose top features to visualize:
#    pick top variance features (you can change top_k)
top_k = 8
var = df[numeric_cols].var().sort_values(ascending=False)
top_feats = list(var.index[:top_k])
print("Top features (by variance):", top_feats)
print()

# 9) boxplots (feature distribution by class)
if target:
    for col in top_feats:
        plt.figure(figsize=(6,3))
        sns.boxplot(x=target, y=col, data=df, showfliers=False)
        plt.title(f"{col} by {target}")
        plt.tight_layout()
        plt.show()

# 10) KDE / distribution plots
if target:
    for col in top_feats:
        plt.figure(figsize=(6,3))
        a = df[df[target] == df[target].unique()[0]][col].dropna()
        b = df[df[target] != df[target].unique()[0]][col].dropna()
        sns.kdeplot(a, label=f"{target}={df[target].unique()[0]}", fill=False)
        sns.kdeplot(b, label=f"{target}≠{df[target].unique()[0]}", fill=False)
        plt.title(f"Distribution: {col}")
        plt.legend()
        plt.tight_layout()
        plt.show()

# 11) correlation with target: pick top correlated numeric features then heatmap
if target:
    corr_with_target = df[numeric_cols + [target]].corr()[target].abs().sort_values(ascending=False)
    top_corr_feats = list(corr_with_target.index[1:13])  # skip target itself, up to 12 features
    print("Top features by absolute correlation with target:")
    print(corr_with_target.head(15))
    if len(top_corr_feats) > 1:
        plt.figure(figsize=(10,8))
        sns.heatmap(df[top_corr_feats].corr(), annot=True, fmt=".2f", cmap='coolwarm')
        plt.title("Correlation of top features")
        plt.tight_layout()
        plt.show()

# 12) group statistics (median) for top features
if target:
    medians = df.groupby(target)[top_feats].median().T
    print("Median by class for top features:")
    print(medians)
    print()
