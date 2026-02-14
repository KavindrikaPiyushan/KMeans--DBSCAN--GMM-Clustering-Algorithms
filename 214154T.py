# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# %%
df = pd.read_csv("customer_segmentation_dataset.csv")
df.head()

# %%
df = df.dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# %%
kmeans = KMeans(n_clusters=3, random_state=42)
k_labels = kmeans.fit_predict(X_scaled)

# %%
dbscan = DBSCAN(eps=0.7, min_samples=5)
d_labels = dbscan.fit_predict(X_scaled)

# %%
gmm = GaussianMixture(n_components=3, random_state=42)
g_labels = gmm.fit_predict(X_scaled)

# %%
print("KMeans Silhouette:", silhouette_score(X_scaled, k_labels))

mask = d_labels != -1
if len(set(d_labels[mask])) > 1:
    print("DBSCAN Silhouette:", silhouette_score(X_scaled[mask], d_labels[mask]))
else:
    print("DBSCAN Silhouette: Not valid")

print("GMM Silhouette:", silhouette_score(X_scaled, g_labels))

# %%
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# %%
plt.figure()
plt.scatter(X_pca[:,0], X_pca[:,1], c=k_labels)
plt.title("K-Means Clusters")
plt.show()

# %%
plt.figure()
plt.scatter(X_pca[:,0], X_pca[:,1], c=d_labels)
plt.title("DBSCAN Clusters")
plt.show()

# %%
plt.figure()
plt.scatter(X_pca[:,0], X_pca[:,1], c=g_labels)
plt.title("GMM Clusters")
plt.show()


