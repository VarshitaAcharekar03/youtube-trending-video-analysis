from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_code_cell(
        """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

csv_path = ROOT / "data" / "processed" / "trending_videos_clean.csv"
if not csv_path.exists():
    csv_path = ROOT / "data" / "raw" / "trending_videos.csv"

df = pd.read_csv(csv_path)
print("Shape:", df.shape)
missing = df.isna().sum()
print("Missing columns:\\n", missing[missing > 0])
"""
    ),
    nbf.v4.new_code_cell(
        """ius = df[df["trending_country"].isin(["IN", "US"])].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["views"].clip(lower=1), bins=40, color="#38bdf8")
axes[0].set_xscale("log")
axes[0].set_title("Views Distribution (Log X)")
axes[0].set_xlabel("Views")
axes[0].set_ylabel("Count")

for country, grp in ius.groupby("trending_country"):
    grp["engagement_score"].dropna().plot(kind="kde", ax=axes[1], label=country)
axes[1].set_title("Engagement Score KDE: IN vs US")
axes[1].set_xlabel("Engagement Score")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "01_views_and_engagement_ius.png", dpi=180)
plt.show()
"""
    ),
    nbf.v4.new_code_cell(
        """cat_piv = ius.pivot_table(
    index="category",
    columns="trending_country",
    values="engagement_score",
    aggfunc="mean",
).dropna()

cat_piv.sort_values("IN", ascending=True).plot(kind="barh", figsize=(10, 6))
plt.title("Mean Engagement Score by Category (IN vs US)")
plt.xlabel("Mean Engagement Score")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_category_engagement_in_vs_us.png", dpi=180)
plt.show()
"""
    ),
    nbf.v4.new_code_cell(
        """num_cols = [
    c for c in [
        "views",
        "likes",
        "comments",
        "engagement_score",
        "clickbait_score",
        "days_to_trend",
        "duration_seconds",
    ]
    if c in df.columns
]
corr = df[num_cols].corr(numeric_only=True)

plt.figure(figsize=(8, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Pearson r")
plt.xticks(range(len(num_cols)), num_cols, rotation=35, ha="right")
plt.yticks(range(len(num_cols)), num_cols)
plt.title("Numeric Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_correlation_heatmap.png", dpi=180)
plt.show()
"""
    ),
]

out = Path("notebooks/youtube_trending_analysis.ipynb")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(nbf.writes(nb), encoding="utf-8")
print("Wrote", out)

