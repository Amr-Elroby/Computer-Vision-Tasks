import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Generate virtual data points
np.random.seed(123)

points_1 = np.random.randn(80, 2) * 1.3 + [3, 3]
points_2 = np.random.randn(80, 2) * 1.3 + [9, 4]
points_3 = np.random.randn(80, 2) * 1.3 + [5, 10]

# Combine all points
X = np.vstack((points_1, points_2, points_3))

# 2. Apply K-Means Algorithm
kmeans = KMeans(
    n_clusters=3,
    random_state=123,
    n_init=15
)

kmeans.fit(X)

# 3. Get cluster labels and centroids
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

# 4. Visualize the results
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap='coolwarm',
    s=45,
    label='Data Points'
)

# Plot centroids
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    c='yellow',
    marker='*',
    s=400,
    edgecolors='black',
    label='Centroids'
)

plt.title("K-Means Clustering on Virtual Points (k = 3)")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig("kmeans_three_clusters.png", dpi=150)
plt.show()

# 5. Print results
print("Number of Clusters:", kmeans.n_clusters)
print("Inertia:", round(kmeans.inertia_, 2))
print("\nCentroids:")
print(centroids)

print("\nCluster Distribution:")
for i in range(kmeans.n_clusters):
    print(f"Cluster {i}: {np.sum(labels == i)} points")
