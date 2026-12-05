from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

#Loading files
root = Path(__file__).resolve().parents[1]
data = root / "data" / "processed"
figures_dir = root / "reports" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)
path_train = data / "train_emb.npy"
X_train = np.load(path_train)
path_train = data / "y_train.npy"
y_train = np.load(path_train)

#PCA
components = 50
pca = PCA(n_components=components,random_state=42)
pca_90 = PCA(n_components=0.9, random_state = 12)
pca.fit(X_train)
pca_90.fit(X_train)

#Display variance accumulation
print(f"Number of components to explain 90% of variance: {len(pca_90.explained_variance_ratio_)}")
accumulation = np.cumsum(pca.explained_variance_ratio_) * 100
x_comp = np.arange(1,components+1)
plt.figure(figsize =(8,5))
plt.plot(x_comp,accumulation,marker="o",markersize=3,linewidth=2,color="#1f77b4",label = "Accumulative Variance")
plt.title("Accumulative Variance of the first 50 components of PCA")
plt.xlabel("N of components")
plt.ylabel("Accumulative Variance (%)")
plt.tight_layout()
plt.savefig(figures_dir / "pca_variance.png")
plt.show()

#2D PCA plot
colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
names_feat = ["feature","bug","doc","question"]
X_pca = pca.transform(X_train)
plt.figure(figsize=(8, 5))
for class_idx, (class_name, color) in enumerate(zip(names_feat, colors)):
    mask = (y_train == class_idx)
    plt.scatter(
        X_pca[mask, 0],  # PC1
        X_pca[mask, 1],  # PC2
        label=f"{class_name} (n={mask.sum()})",
        color=color,
        alpha=0.35,   
        s=15,            
        edgecolors="none"
    )

var_pc1 = pca.explained_variance_ratio_[0] * 100
var_pc2 = pca.explained_variance_ratio_[1] * 100

plt.xlabel(f"PC1 ({var_pc1:.2f}% explained variance)")
plt.ylabel(f"PC2 ({var_pc2:.2f}% explained variance)")
plt.title("2D PCA of Issues (PC1 vs PC2)")

leg = plt.legend(title="Clase", loc="best")
for lh in leg.legend_handles:
    lh.set_alpha(1.0)

plt.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(figures_dir / "pca_classes.png")
plt.show()

#2D PCA of repos (plot)
path_parquet = data / "train_full.parquet"
df = pd.read_parquet(path_parquet)
names_repo = ["supabase","scikit","transformers","fastapi"]
plt.figure(figsize=(8, 5))
for repo_name, color in zip(names_repo, colors):
    mask = df["repo"] == repo_name
    
    plt.scatter(
        X_pca[mask, 0],  # PC1 (los mismos ejes de antes)
        X_pca[mask, 1],  # PC2
        label=f"{repo_name} (n={mask.sum()})",
        color=color,
        alpha=0.35,
        s=15,
        edgecolors="none"
    )

plt.xlabel(f"PC1 ({var_pc1:.2f}% explained variance)")
plt.ylabel(f"PC2 ({var_pc2:.2f}% explained variance)")
plt.title("2D PCA based on repositories (PC1 vs PC2)")

leg = plt.legend(title="Repository", loc="best")
for lh in leg.legend_handles:
    lh.set_alpha(1.0)

plt.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(figures_dir / "pca_repos.png")
plt.show()
