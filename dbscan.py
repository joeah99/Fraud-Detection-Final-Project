import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler, LabelEncoder
import hdbscan

# Load dataset
df = pd.read_csv("credit_card_transactions.csv")

# Sample data for scalability
df_sample = df.sample(frac=0.25, random_state=42)

# Encode categorical variables
le = LabelEncoder()
df_sample['category_encoded'] = le.fit_transform(df_sample['category'])
df_sample['gender_encoded'] = le.fit_transform(df_sample['gender'])
df_sample['state_encoded'] = le.fit_transform(df_sample['state'])
df_sample['job_encoded'] = le.fit_transform(df_sample['job'])

# Feature selection
features = df_sample[
    ['category_encoded', 'amt', 'gender_encoded', 'city_pop', 'job_encoded']
]

# Scale features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# HDBSCAN clustering
clusterer = hdbscan.HDBSCAN(min_cluster_size=500)
df_sample['cluster'] = clusterer.fit_predict(scaled_features)

# Remove noise points
df_filtered = df_sample[df_sample['cluster'] != -1]

# --- Visualization (expects PCA columns to already exist) ---
plt.figure(figsize=(10, 6))
plt.scatter(
    df_filtered['pca_1'],
    df_filtered['pca_2'],
    c=df_filtered['cluster'],
    cmap='Spectral',
    s=10
)

plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("PCA Projection of HDBSCAN Clusters")

unique_clusters = np.unique(df_filtered['cluster'])
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_clusters)))

legend_handles = [
    mpatches.Patch(color=colors[i], label=f"Cluster {cluster}")
    for i, cluster in enumerate(unique_clusters)
]

plt.legend(
    handles=legend_handles,
    title="Clusters",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()

# Cluster averages
selected_features = [
    'category_encoded', 'amt', 'gender_encoded',
    'city_pop', 'job_encoded', 'is_fraud'
]

df_clustered = df_sample[df_sample['cluster'] != -1]
cluster_averages = df_clustered.groupby('cluster')[selected_features].mean()

print(cluster_averages.round(2))
