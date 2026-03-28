import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "Data", "RT_IOT2022.csv")
OUT_DIR = os.path.join(ROOT, "plots")
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_fig(filename: str):
    path = os.path.join(OUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return path


# Load data
raw_df = pd.read_csv(DATA_PATH)
df = raw_df.copy()
if "no" in df.columns:
    df = df.drop(columns=["no"])

# Target / features
y_name = "Attack_type"
if y_name not in df.columns:
    raise ValueError("Attack_type column not found in dataset")

X = df.drop(columns=[y_name])
y = df[y_name]

# Common preprocessing for projection plots
X_encoded = pd.get_dummies(X, columns=[c for c in ["proto", "service"] if c in X.columns])
le = LabelEncoder()
y_encoded = le.fit_transform(y)
class_names = list(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 1) Class distribution
plt.figure(figsize=(14, 6))
order = y.value_counts().index
sns.countplot(data=df, x=y_name, order=order, palette="viridis")
plt.title("Class Distribution (Absolute Counts)")
plt.xlabel("Attack Type")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
save_fig("class_distribution.png")

# 2) Class distribution in log scale
plt.figure(figsize=(14, 6))
counts = y.value_counts().sort_values(ascending=False)
ax = sns.barplot(x=counts.index, y=counts.values, palette="magma")
ax.set_yscale("log")
plt.title("Class Distribution (Log-Scale)")
plt.xlabel("Attack Type")
plt.ylabel("Count (log scale)")
plt.xticks(rotation=45, ha="right")
save_fig("class_distribution_log_scale.png")

# 3) Correlation heatmap for top-variance features
numeric_data = X.select_dtypes(include=np.number)
if numeric_data.shape[1] >= 2:
    var_series = numeric_data.var().sort_values(ascending=False)
    top_features = list(var_series.head(min(25, len(var_series))).index)
    corr = numeric_data[top_features].corr()

    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Top-Variance Feature Correlation Heatmap")
    save_fig("top25_correlation_heatmap.png")
else:
    top_features = list(numeric_data.columns)

# 4) Log distributions for top-variance features (combined)
if len(top_features) > 0:
    top5 = top_features[: min(5, len(top_features))]
    sample_df = numeric_data.sample(n=min(20000, len(numeric_data)), random_state=42).copy()

    fig, axes = plt.subplots(len(top5), 1, figsize=(12, 3 * len(top5)))
    if len(top5) == 1:
        axes = [axes]

    for i, feat in enumerate(top5):
        vals = sample_df[feat].replace([np.inf, -np.inf], np.nan).dropna()
        transformed = np.log1p(vals - vals.min() + 1)
        sns.histplot(transformed, bins=60, kde=True, ax=axes[i], color="#2a9d8f")
        axes[i].set_title(f"Log-Transformed Distribution: {feat}")
        axes[i].set_xlabel("log1p transformed value")
        axes[i].set_ylabel("Frequency")

    save_fig("log_distributions_top5_features.png")

# 5) Boxplots for top 3 numeric features by class (sampled for readability)
if len(top_features) >= 3:
    top3 = top_features[:3]
    sampled = df[[y_name] + top3].sample(n=min(30000, len(df)), random_state=42)

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    for i, feat in enumerate(top3):
        sns.boxplot(data=sampled, x=y_name, y=feat, ax=axes[i], showfliers=False)
        axes[i].set_title(f"Class-wise Boxplot: {feat}")
        axes[i].set_xlabel("Attack Type")
        axes[i].set_ylabel(feat)
        axes[i].tick_params(axis="x", rotation=45)

    save_fig("boxplots_top3_features_by_class.png")

# 6) PCA 2D projection
sample_idx = np.random.RandomState(42).choice(len(X_train_scaled), size=min(20000, len(X_train_scaled)), replace=False)
X_proj = X_train_scaled[sample_idx]
y_proj = y_train[sample_idx]

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_proj)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_proj, cmap="tab20", alpha=0.6, s=8)
handles, _ = scatter.legend_elements(num=len(class_names))
plt.legend(handles, class_names, title="Attack Type", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.title("PCA 2D Projection of Training Data")
plt.xlabel("PC1")
plt.ylabel("PC2")
save_fig("pca_2d_class_projection.png")

# Notebook-reported benchmark metrics for model comparison plots
metrics = pd.DataFrame(
    {
        "Model": [
            "RandomForest",
            "XGBoost",
            "LightGBM",
            "CatBoost",
            "ExtraTrees",
            "GradientBoosting",
            "LogisticRegression",
            "SVM",
            "KNN",
            "MLP",
        ],
        "Accuracy": [0.9985, 0.9982, 0.9254, 0.9979, 0.9985, 0.9979, 0.9921, 0.9940, 0.9965, 0.9965],
        "MacroF1": [0.9696, 0.9796, 0.5086, 0.9772, 0.9598, 0.9684, 0.9376, 0.9310, 0.9624, 0.9670],
    }
)

# 7) Accuracy bar plot
acc_sorted = metrics.sort_values("Accuracy", ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(data=acc_sorted, x="Model", y="Accuracy", palette="Blues_r")
plt.title("Model Comparison by Accuracy")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=35, ha="right")
plt.ylim(0.90, 1.01)
save_fig("model_accuracy_comparison.png")

# 8) Macro-F1 bar plot
f1_sorted = metrics.sort_values("MacroF1", ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(data=f1_sorted, x="Model", y="MacroF1", palette="Greens_r")
plt.title("Model Comparison by Macro-F1")
plt.xlabel("Model")
plt.ylabel("Macro-F1")
plt.xticks(rotation=35, ha="right")
plt.ylim(0.45, 1.01)
save_fig("model_macrof1_comparison.png")

# 9) Accuracy vs Macro-F1 scatter
plt.figure(figsize=(10, 7))
sns.scatterplot(data=metrics, x="Accuracy", y="MacroF1", hue="Model", s=120)
for _, row in metrics.iterrows():
    plt.text(row["Accuracy"] + 0.0002, row["MacroF1"] + 0.002, row["Model"], fontsize=8)
plt.title("Accuracy vs Macro-F1 Trade-off")
plt.xlabel("Accuracy")
plt.ylabel("Macro-F1")
plt.xlim(0.92, 1.001)
plt.ylim(0.48, 1.001)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
save_fig("model_accuracy_vs_macrof1_scatter.png")

# 10) Combined metric heatmap
hm = metrics.set_index("Model")[["Accuracy", "MacroF1"]]
plt.figure(figsize=(7, 6))
sns.heatmap(hm, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0.45, vmax=1.0)
plt.title("Model Metrics Heatmap")
save_fig("model_metrics_heatmap.png")

print(f"Exported plots to: {OUT_DIR}")
for fname in sorted(os.listdir(OUT_DIR)):
    if fname.lower().endswith(".png"):
        print(fname)
