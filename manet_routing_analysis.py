"""
Performance Analysis of MANET Routing Protocols Using Supervised Machine Learning
Student : B C Nihaal Pemmaiah (USN: 1JB24AI006)
Course  : Machine Learning (23AII503) - Capstone Project (2026-27)
Dept.   : Artificial Intelligence and Machine Learning, SJB Institute of Technology (SJBIT), Bengaluru

Run:
    python manet_routing_analysis.py

Outputs:
    - figures/*.png                (16 publication-quality EDA & model evaluation figures)
    - results/metrics_summary.json (complete held-out test metrics, 5-fold CV, and sample prediction)
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve, auc
)

RAW_PATH = os.path.join("data", "manet_routing_protocols.csv")
DATA_PATH = os.path.join("data", "manet_routing_protocols.csv")
FIG_DIR = "figures"
OUT_JSON = os.path.join("results", "metrics_summary.json")
os.makedirs("results", exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
})

PRIMARY = "#1e3a5f"
TEAL = "#0f766e"
AMBER = "#d97706"
CORAL = "#c2410c"
SLATE = "#64748b"
PURPLE = "#6d28d9"

# 1. Load & Prepare Clean WiFi MANET Subset (AODV, DSR, OLSR)
if not os.path.exists(DATA_PATH):
    raw = pd.read_csv(RAW_PATH)
    wifi = raw[raw["stack"] == "WiFi"].copy()
    keep_cols = [
        "routing", "mobility_model", "node_count", "ttl_hops",
        "packet_size_bytes", "pps", "rssi_dbm", "snr_db",
        "neighbor_count", "speed_mps", "channel_busy_ratio",
        "queue_len_norm", "link_changes_per_s", "collisions",
        "mac_retries", "mac_tx_attempts", "PRR", "ETX",
        "delay_ms", "jitter_ms", "queue_drops", "cause_label"
    ]
    wifi = wifi[keep_cols].dropna().drop_duplicates().reset_index(drop=True)
    # Stratified 5,000-row benchmark sample preserving exact (routing, cause_label) proportions
    strat_key = wifi["routing"] + "_" + wifi["cause_label"]
    df, _ = train_test_split(wifi, train_size=5000, stratify=strat_key, random_state=42)
    df = df.reset_index(drop=True)
    df.to_csv(DATA_PATH, index=False)
else:
    df = pd.read_csv(DATA_PATH)

n_rows, n_cols = df.shape
n_dups = int(df.duplicated().sum())
n_nulls = int(df.isnull().sum().sum())

le = LabelEncoder()
y = le.fit_transform(df["cause_label"])
class_names = le.classes_.tolist()
n_classes = len(class_names)

# Protocol-level performance summary (for MANET Routing Protocol Analysis)
proto_stats = {}
for proto in ["AODV", "DSR", "OLSR"]:
    sub = df[df["routing"] == proto]
    proto_stats[proto] = {
        "count": int(len(sub)),
        "prr_mean": round(float(sub["PRR"].mean()), 4),
        "delay_mean": round(float(sub["delay_ms"].mean()), 2),
        "jitter_mean": round(float(sub["jitter_ms"].mean()), 2),
        "etx_mean": round(float(sub["ETX"].mean()), 4),
        "collisions_mean": round(float(sub["collisions"].mean()), 3),
        "queue_drops_mean": round(float(sub["queue_drops"].mean()), 3),
        "benign_pct": round(float((sub["cause_label"] == "benign").mean() * 100), 2),
    }

# 2. Stratified 80/20 split BEFORE feature engineering, encoding & scaling
X_raw = df.drop(columns=["cause_label"]).copy()
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, stratify=y, random_state=42
)

# 3. Domain Feature Engineering + One-Hot Encoding (applied identically post-split)
ROUTING_CATS = ["AODV", "DSR", "OLSR"]
MOB_CATS = ["GaussMarkov", "RandomWaypoint", "Static"]

def preprocess_features(frame):
    d = frame.copy()
    d["Throughput_Est_kbps"] = (d["packet_size_bytes"] * 8.0 * d["pps"] * d["PRR"]) / 1000.0
    d["MAC_Overhead_Ratio"] = (d["mac_retries"] + d["collisions"]) / (d["mac_tx_attempts"] + 1.0)
    d["Congestion_Delay_Index"] = d["queue_len_norm"] * d["delay_ms"]
    for rc in ROUTING_CATS:
        d[f"routing_{rc}"] = (d["routing"] == rc).astype(float)
    for mc in MOB_CATS:
        d[f"mob_{mc}"] = (d["mobility_model"] == mc).astype(float)
    d = d.drop(columns=["routing", "mobility_model"])
    return d

X_train_fe = preprocess_features(X_train_raw)
X_test_fe = preprocess_features(X_test_raw)
feature_names = X_train_fe.columns.tolist()

# 4. Leak-free Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_fe)
X_test_scaled = scaler.transform(X_test_fe)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 5. EDA Figures (1-4)
# Fig 1: Protocol Distribution & Performance Regime Balance
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
p_counts = df["routing"].value_counts().reindex(["OLSR", "AODV", "DSR"])
axes[0].bar(p_counts.index, p_counts.values, color=[PRIMARY, TEAL, AMBER], alpha=0.9, width=0.55)
for i, v in enumerate(p_counts.values):
    axes[0].text(i, v + 45, f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[0].set_ylim(0, max(p_counts.values) * 1.2)
axes[0].set_ylabel("Number of Network Flows")
axes[0].set_title("MANET Routing Protocol Distribution")
axes[0].grid(axis="y", alpha=0.3)

c_counts = df["cause_label"].value_counts()
colors_c = [TEAL, PRIMARY, AMBER, CORAL, PURPLE]
axes[1].bar([c.capitalize() for c in c_counts.index], c_counts.values, color=colors_c, alpha=0.9, width=0.6)
for i, v in enumerate(c_counts.values):
    axes[1].text(i, v + 45, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[1].set_ylim(0, max(c_counts.values) * 1.18)
axes[1].set_ylabel("Number of Flows")
axes[1].set_title("Packet-Loss & Performance Regime Classes")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig1_protocol_and_regime.png", bbox_inches="tight")
plt.close()

# Fig 2: Comparative MANET Routing Protocol QoS Performance (AODV vs DSR vs OLSR) across Mobility Models
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
piv_prr = df.pivot_table(index="mobility_model", columns="routing", values="PRR", aggfunc="mean").reindex(["Static", "GaussMarkov", "RandomWaypoint"])[["AODV", "DSR", "OLSR"]]
piv_prr.plot(kind="bar", ax=axes[0], color=[PRIMARY, TEAL, AMBER], alpha=0.9, width=0.72)
axes[0].set_ylim(0.84, 0.96)
axes[0].set_ylabel("Mean Packet Reception Ratio (PRR)")
axes[0].set_xlabel("")
axes[0].set_title("PRR Across Mobility Models by Protocol")
axes[0].tick_params(axis="x", rotation=12)
axes[0].legend(title="Protocol", fontsize=8, title_fontsize=8.5)
axes[0].grid(axis="y", alpha=0.3)

piv_del = df.pivot_table(index="cause_label", columns="routing", values="delay_ms", aggfunc="mean")[["AODV", "DSR", "OLSR"]]
piv_del.index = [c.capitalize() for c in piv_del.index]
piv_del.plot(kind="bar", ax=axes[1], color=[PRIMARY, TEAL, AMBER], alpha=0.9, width=0.72)
axes[1].set_ylabel("Mean End-to-End Delay (ms)")
axes[1].set_xlabel("")
axes[1].set_title("End-to-End Delay Across Regimes by Protocol")
axes[1].tick_params(axis="x", rotation=20)
axes[1].legend(title="Protocol", fontsize=8, title_fontsize=8.5)
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig2_protocol_performance_eda.png", bbox_inches="tight")
plt.close()

# Fig 3: Key MANET Telemetry Distributions (2x2)
fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.2))
dist_cols = [
    ("PRR", "Packet Reception Ratio (PRR)", PRIMARY),
    ("delay_ms", "End-to-End Delay (ms)", TEAL),
    ("channel_busy_ratio", "Channel Busy Ratio (0–1)", AMBER),
    ("speed_mps", "Node Mobility Speed (m/s)", CORAL),
]
for ax, (col, title, color) in zip(axes.flat, dist_cols):
    sns.histplot(df[col], bins=26, kde=True, ax=ax, color=color, alpha=0.72, edgecolor="white")
    ax.axvline(df[col].mean(), color="#111827", linestyle="--", linewidth=1.2, label=f"Mean: {df[col].mean():.2f}")
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig3_network_distributions.png", bbox_inches="tight")
plt.close()

# Fig 4: Correlation Heatmap of Key Numeric + Engineered Features
corr_cols = [
    "node_count", "pps", "snr_db", "speed_mps", "channel_busy_ratio",
    "queue_len_norm", "link_changes_per_s", "collisions", "mac_retries",
    "PRR", "ETX", "delay_ms", "jitter_ms", "Throughput_Est_kbps",
    "MAC_Overhead_Ratio", "Congestion_Delay_Index"
]
corr_df = X_train_fe[corr_cols].corr()
fig, ax = plt.subplots(figsize=(8.6, 6.4))
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.4, cbar_kws={"shrink": 0.78}, annot_kws={"size": 6.8}, ax=ax)
ax.set_title("Pearson Correlation Matrix of MANET Telemetry & Engineered Features")
plt.xticks(rotation=40, ha="right", fontsize=7.8)
plt.yticks(rotation=0, fontsize=7.8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig4_correlation_heatmap.png", bbox_inches="tight")
plt.close()

# 6. KNN Hyperparameter Sweep (Fig 5)
k_vals = [3, 5, 7, 9, 11, 15, 19, 25]
uni_cv, dist_cv = [], []
for k in k_vals:
    s_u = cross_val_score(KNeighborsClassifier(n_neighbors=k, weights="uniform"), X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()
    s_d = cross_val_score(KNeighborsClassifier(n_neighbors=k, weights="distance"), X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()
    uni_cv.append(s_u)
    dist_cv.append(s_d)

best_k_idx = int(np.argmax(dist_cv))
k_selected = k_vals[best_k_idx]

fig, ax = plt.subplots(figsize=(7.6, 3.4))
ax.plot(k_vals, [v * 100 for v in uni_cv], marker="o", linewidth=2, color=PRIMARY, label="Uniform KNN (5-Fold CV)")
ax.plot(k_vals, [v * 100 for v in dist_cv], marker="s", linewidth=2, color=TEAL, label="Weighted KNN (Distance, 5-Fold CV)")
ax.axvline(k_selected, color=CORAL, linestyle="--", linewidth=1.3, label=f"Selected k = {k_selected}")
ax.set_xticks(k_vals)
ax.set_xlabel("Number of Neighbors (k)")
ax.set_ylabel("5-Fold CV Accuracy (%)")
ax.set_title("KNN & Weighted KNN Hyperparameter Tuning Across Neighborhood Size (k)")
ax.legend(frameon=True, fontsize=8.5)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig5_knn_k_tuning.png", bbox_inches="tight")
plt.close()

# 7. Train All 6 Syllabus Models
model_specs = [
    ("Logistic Regression", LogisticRegression(max_iter=1500, C=1.0, random_state=42), True),
    ("Decision Tree", DecisionTreeClassifier(criterion="gini", max_depth=8, min_samples_leaf=5, random_state=42), False),
    (f"KNN (k={k_selected})", KNeighborsClassifier(n_neighbors=k_selected, weights="uniform"), True),
    (f"Weighted KNN (k={k_selected})", KNeighborsClassifier(n_neighbors=k_selected, weights="distance"), True),
    ("Gaussian Naive Bayes", GaussianNB(), True),
    ("ANN (MLP)", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                                alpha=0.001, max_iter=400, early_stopping=True,
                                validation_fraction=0.15, n_iter_no_change=20, random_state=42), True),
]

y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
results_models = {}
trained_models = {}
roc_store = {}

def plot_per_class_heatmap(report_dict, title, out_path):
    mat = np.array([[report_dict[c]["precision"], report_dict[c]["recall"], report_dict[c]["f1-score"]] for c in class_names])
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.5, vmax=1.0,
                xticklabels=["Precision", "Recall", "F1-Score"],
                yticklabels=[c.capitalize() for c in class_names],
                linewidths=0.5, cbar_kws={"shrink": 0.85}, ax=ax)
    ax.set_title(title)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_cm(cm, title, out_path, cmap="Blues"):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                xticklabels=[c.capitalize() for c in class_names],
                yticklabels=[c.capitalize() for c in class_names],
                linewidths=0.5, cbar_kws={"shrink": 0.82}, ax=ax)
    ax.set_xlabel("Predicted Regime")
    ax.set_ylabel("Actual Regime")
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

for name, clf, use_scaled in model_specs:
    Xtr = X_train_scaled if use_scaled else X_train_fe.values
    Xte = X_test_scaled if use_scaled else X_test_fe.values

    clf.fit(Xtr, y_train)
    preds = clf.predict(Xte)
    probs = clf.predict_proba(Xte)
    cv_scores = cross_val_score(clf, Xtr, y_train, cv=cv, scoring="accuracy")

    acc = float(accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, average="macro", zero_division=0))
    rec = float(recall_score(y_test, preds, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
    roc_auc_val = float(roc_auc_score(y_test_bin, probs, multi_class="ovr", average="macro"))
    cm = confusion_matrix(y_test, preds)
    rep = classification_report(y_test, preds, target_names=class_names, output_dict=True, zero_division=0)

    # Macro-averaged ROC curve
    all_fpr = np.unique(np.concatenate([roc_curve(y_test_bin[:, i], probs[:, i])[0] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], probs[:, i])
        mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
    mean_tpr /= n_classes
    roc_store[name] = (all_fpr, mean_tpr, roc_auc_val)

    per_class = {
        c: {
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
        for c in class_names
    }

    results_models[name] = {
        "accuracy": acc,
        "correct": int((preds == y_test).sum()),
        "total": int(len(y_test)),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc_val,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "per_class": per_class,
        "cm": cm.tolist(),
    }
    trained_models[name] = (clf, use_scaled, rep, cm)

    print(f"{name:22s} | Acc: {acc*100:6.2f}% ({int((preds==y_test).sum())}/{len(y_test)}) | "
          f"Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {roc_auc_val:.4f} | "
          f"CV: {cv_scores.mean()*100:.2f}%±{cv_scores.std()*100:.2f}%")

# Model-specific figures (6-13)
plot_per_class_heatmap(trained_models["Logistic Regression"][2],
                       "Logistic Regression — Per-Class Classification Metrics", f"{FIG_DIR}/fig6_logreg_heatmap.png")
plot_cm(trained_models["Decision Tree"][3],
        "Decision Tree Classifier — Confusion Matrix (Held-Out Test Set, n = 1,000)", f"{FIG_DIR}/fig7_dt_cm.png")
plot_per_class_heatmap(trained_models["Decision Tree"][2],
                       "Decision Tree Classifier — Per-Class Classification Metrics", f"{FIG_DIR}/fig8_dt_heatmap.png")
plot_per_class_heatmap(trained_models[f"Weighted KNN (k={k_selected})"][2],
                       f"Weighted KNN (k = {k_selected}) — Per-Class Classification Metrics", f"{FIG_DIR}/fig9_wknn_heatmap.png")
plot_per_class_heatmap(trained_models["Gaussian Naive Bayes"][2],
                       "Gaussian Naïve Bayes — Per-Class Classification Metrics", f"{FIG_DIR}/fig10_nb_heatmap.png")

# Fig 11: ANN Loss & Validation Accuracy
ann_clf = trained_models["ANN (MLP)"][0]
fig, ax1 = plt.subplots(figsize=(7.6, 3.4))
epochs = range(1, len(ann_clf.loss_curve_) + 1)
ax1.plot(epochs, ann_clf.loss_curve_, color=PRIMARY, linewidth=2, label="Training Cross-Entropy Loss")
ax1.set_xlabel("Training Epoch")
ax1.set_ylabel("Training Loss", color=PRIMARY)
ax1.tick_params(axis="y", labelcolor=PRIMARY)
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(epochs, [s * 100 for s in ann_clf.validation_scores_], color=TEAL, linewidth=2, linestyle="--", label="Validation Accuracy (%)")
ax2.set_ylabel("Validation Accuracy (%)", color=TEAL)
ax2.tick_params(axis="y", labelcolor=TEAL)
ax1.set_title(f"ANN (MLP 64-32) Learning Curve (Early Stopped at Epoch {len(ann_clf.loss_curve_)})")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig11_ann_loss.png", bbox_inches="tight")
plt.close()

plot_per_class_heatmap(trained_models["ANN (MLP)"][2],
                       "Artificial Neural Network (MLP) — Per-Class Classification Metrics", f"{FIG_DIR}/fig12_ann_heatmap.png")

# Fig 13: Decision Tree Feature Importance (Top 10)
dt_clf = trained_models["Decision Tree"][0]
dt_imp = dict(sorted(zip(feature_names, dt_clf.feature_importances_.tolist()), key=lambda x: x[1], reverse=True))
top10_imp = list(dt_imp.items())[:10]
fig, ax = plt.subplots(figsize=(7.8, 3.8))
names_imp = [x[0] for x in top10_imp][::-1]
vals_imp = [x[1] for x in top10_imp][::-1]
bars = ax.barh(names_imp, vals_imp, color=PRIMARY, alpha=0.9)
for b, v in zip(bars, vals_imp):
    ax.text(v + 0.005, b.get_y() + b.get_height()/2, f"{v:.4f}", va="center", fontsize=8.5)
ax.set_xlim(0, max(vals_imp) * 1.18)
ax.set_xlabel("Gini Importance")
ax.set_title("Top-10 Feature Importances — Decision Tree Classifier")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig13_feature_importance.png", bbox_inches="tight")
plt.close()

# Fig 14: Macro-Averaged OvR ROC Curves
fig, ax = plt.subplots(figsize=(7.6, 4.4))
palette = [PRIMARY, TEAL, AMBER, CORAL, PURPLE, "#0284c7"]
for (name, (fpr, tpr, auc_v)), col in zip(roc_store.items(), palette):
    ax.plot(fpr, tpr, linewidth=2.0, color=col, label=f"{name} (AUC = {auc_v:.4f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, alpha=0.6, label="Random Baseline (0.5000)")
ax.set_xlabel("False Positive Rate (Macro-Averaged)")
ax.set_ylabel("True Positive Rate (Macro-Averaged)")
ax.set_title("Macro-Averaged One-vs-Rest ROC Curves Across All Six Classifiers")
ax.legend(loc="lower right", fontsize=8.2, frameon=True)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig14_roc_curves.png", bbox_inches="tight")
plt.close()

# Fig 15: Model Comparison Grouped Bar Chart
fig, ax = plt.subplots(figsize=(8.6, 3.8))
m_names = list(results_models.keys())
x = np.arange(len(m_names))
w = 0.26
accs = [results_models[k]["accuracy"] * 100 for k in m_names]
f1s = [results_models[k]["f1"] * 100 for k in m_names]
cvs = [results_models[k]["cv_mean"] * 100 for k in m_names]
ax.bar(x - w, accs, width=w, label="Test Accuracy (%)", color=PRIMARY)
ax.bar(x, f1s, width=w, label="Macro F1 (%)", color=TEAL)
ax.bar(x + w, cvs, width=w, label="5-Fold CV (%)", color=AMBER)
for i in range(len(m_names)):
    ax.text(x[i] - w, accs[i] + 0.6, f"{accs[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(m_names, rotation=16, ha="right", fontsize=8.5)
ax.set_ylim(max(0, min(accs + f1s + cvs) - 10), 104)
ax.set_ylabel("Score (%)")
ax.set_title("Comparative Evaluation of All Six Supervised ML Classifiers (n = 1,000)")
ax.legend(frameon=True, fontsize=8.5, loc="lower right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig15_model_comparison.png", bbox_inches="tight")
plt.close()

# Identify Best Model
best_model_name = max(results_models.keys(), key=lambda k: (results_models[k]["accuracy"], results_models[k]["f1"]))
plot_cm(trained_models[best_model_name][3],
        f"Best Model ({best_model_name}) — Confusion Matrix (n = 1,000)",
        f"{FIG_DIR}/fig16_best_cm.png", cmap="YlGnBu")

# Logistic Regression mean absolute coefficients
lr_clf = trained_models["Logistic Regression"][0]
lr_mean_abs = dict(sorted(zip(feature_names, np.mean(np.abs(lr_clf.coef_), axis=0).tolist()), key=lambda x: x[1], reverse=True))

# Sample Network Flow Prediction using Best Model
sample_flow = pd.DataFrame([{
    "routing": "AODV",
    "mobility_model": "RandomWaypoint",
    "node_count": 60,
    "ttl_hops": 14,
    "packet_size_bytes": 512,
    "pps": 210.0,
    "rssi_dbm": -58.0,
    "snr_db": 36.0,
    "neighbor_count": 85,
    "speed_mps": 2.8,
    "channel_busy_ratio": 0.88,
    "queue_len_norm": 0.86,
    "link_changes_per_s": 0.12,
    "collisions": 4,
    "mac_retries": 3,
    "mac_tx_attempts": 52,
    "PRR": 0.82,
    "ETX": 1.22,
    "delay_ms": 68.5,
    "jitter_ms": 12.4,
    "queue_drops": 2,
}])
sample_fe = preprocess_features(sample_flow)
best_clf, best_scaled_flag, _, _ = trained_models[best_model_name]
sample_X = scaler.transform(sample_fe) if best_scaled_flag else sample_fe.values
pred_idx = int(best_clf.predict(sample_X)[0])
pred_label = class_names[pred_idx]
pred_conf = float(best_clf.predict_proba(sample_X)[0][pred_idx]) * 100.0

# Summary feature stats for Section 4 table
key_num_cols = ["node_count", "packet_size_bytes", "pps", "snr_db", "speed_mps",
                "channel_busy_ratio", "queue_len_norm", "link_changes_per_s",
                "collisions", "PRR", "ETX", "delay_ms", "jitter_ms"]
feat_stats = {}
for c in key_num_cols:
    feat_stats[c] = {
        "min": round(float(df[c].min()), 3),
        "mean": round(float(df[c].mean()), 3),
        "std": round(float(df[c].std()), 3),
        "max": round(float(df[c].max()), 3),
    }

out = {
    "dataset": {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_train": int(len(X_train_fe)),
        "n_test": int(len(X_test_fe)),
        "n_features_final": int(len(feature_names)),
        "n_dups": n_dups,
        "n_nulls": n_nulls,
        "n_classes": n_classes,
        "class_names": class_names,
        "class_counts": {k: int(v) for k, v in df["cause_label"].value_counts().items()},
        "protocol_stats": proto_stats,
        "feature_stats": feat_stats,
    },
    "k_selected": k_selected,
    "models": results_models,
    "dt_feature_importances": dt_imp,
    "lr_mean_abs_coef": lr_mean_abs,
    "ann_epochs": int(len(ann_clf.loss_curve_)),
    "ann_final_loss": round(float(ann_clf.loss_curve_[-1]), 4),
    "best_model": best_model_name,
    "sample_prediction": {
        "input": sample_flow.iloc[0].to_dict(),
        "predicted_regime": pred_label,
        "confidence_pct": round(pred_conf, 2),
    },
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print(f"\nBEST MODEL: {best_model_name} (Acc={results_models[best_model_name]['accuracy']*100:.2f}%, CV={results_models[best_model_name]['cv_mean']*100:.2f}%)")
print(f"Sample prediction: {pred_label} (confidence={pred_conf:.2f}%)")
print(f"ANN epochs={out['ann_epochs']}, final_loss={out['ann_final_loss']}")
print("Top 5 DT importances:", dict(list(dt_imp.items())[:5]))
print("Saved all 16 figures and results/metrics_summary.json.")
