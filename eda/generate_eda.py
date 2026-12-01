
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "manufacturing_dataset_1000_samples.csv"
OUT = BASE / "eda"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="%d-%m-%Y %H:%M", errors="coerce")

numeric = df.select_dtypes(include=np.number)

# 1. Target distribution
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df["Parts_Per_Hour"], bins=20, edgecolor="black")
ax.set_title("Distribution of Parts Per Hour")
ax.set_xlabel("Parts Per Hour")
fig.tight_layout()
fig.savefig(OUT / "01_target_distribution.png", dpi=150)
plt.close(fig)

# 2. Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 9))
corr = numeric.corr().to_numpy()
im = ax.imshow(corr, aspect="auto", vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric.columns)))
ax.set_yticks(range(len(numeric.columns)))
ax.set_xticklabels(numeric.columns, rotation=90, fontsize=7)
ax.set_yticklabels(numeric.columns, fontsize=7)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Numerical Feature Correlation Matrix")
fig.tight_layout()
fig.savefig(OUT / "02_correlation_heatmap.png", dpi=150)
plt.close(fig)

# 3. Output over time
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(df["Timestamp"], df["Parts_Per_Hour"], linewidth=1)
ax.set_title("Parts Per Hour Over Time")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Parts Per Hour")
fig.tight_layout()
fig.savefig(OUT / "03_output_over_time.png", dpi=150)
plt.close(fig)

# 4. Key scatter plots
for i, col in enumerate([
    "Injection_Temperature", "Injection_Pressure", "Cycle_Time",
    "Total_Cycle_Time", "Efficiency_Score", "Machine_Utilization"
], start=4):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df[col], df["Parts_Per_Hour"], alpha=0.65)
    ax.set_title(f"{col} vs Parts Per Hour")
    fig.tight_layout()
    fig.savefig(OUT / f"{i:02d}_{col}_vs_output.png", dpi=150)
    plt.close(fig)

# 5. Category comparisons
for i, col in enumerate([
    "Shift", "Machine_Type", "Material_Grade", "Day_of_Week"
], start=10):
    grouped = df.groupby(col)["Parts_Per_Hour"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped.plot(kind="bar", ax=ax)
    ax.set_title(f"Average Parts Per Hour by {col}")
    ax.set_ylabel("Average Parts Per Hour")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / f"{i:02d}_output_by_{col}.png", dpi=150)
    plt.close(fig)

# Summary tables
missing = df.isna().sum()
correlations = numeric.corr()["Parts_Per_Hour"].sort_values(ascending=False)

summary = {
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "missing_values": {k: int(v) for k, v in missing.items() if int(v) > 0},
    "target_summary": {
        "mean": float(df["Parts_Per_Hour"].mean()),
        "median": float(df["Parts_Per_Hour"].median()),
        "min": float(df["Parts_Per_Hour"].min()),
        "max": float(df["Parts_Per_Hour"].max()),
    },
    "correlation_with_target": {k: float(v) for k, v in correlations.items()},
}
(OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("EDA report generated in:", OUT)
