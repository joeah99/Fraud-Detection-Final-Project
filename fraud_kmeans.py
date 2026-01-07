import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Load and clean data
data = pd.read_csv('cleaned_fraud.csv')
features = ['amt', 'city_pop', 'transaction_hour']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data[features])

# KMeans clustering
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_scaled)
data['cluster'] = kmeans.labels_

# PCA for visualization
pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)

# Scatter plot of clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=components[:, 0],
    y=components[:, 1],
    hue=kmeans.labels_,
    palette='Set2'
)
plt.title("K-Means Clustering (PCA Projection)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend(title='Cluster')
plt.show()

# Cluster Feature Averages
print("Cluster Feature Averages (amt, city_pop, transaction_hour):")
pd.options.display.float_format = '{:.0f}'.format
cluster_summary = data.groupby('cluster')[features].mean()
print(cluster_summary)

# Fraud Rate per Cluster
pd.options.display.float_format = None
print("\nFraud Rate per Cluster:")
fraud_rate = data.groupby('cluster')['is_fraud'].mean()
print(fraud_rate)

# Count of Fraud/Non-Fraud per Cluster
print("\nCount of Fraud/Non-Fraud per Cluster:")
fraud_count = data.groupby(['cluster', 'is_fraud']).size().unstack(fill_value=0)
fraud_count.columns = ['Non-Fraud', 'Fraud']
print(fraud_count)

# Cluster Sizes
print("\nNumber of Samples in Each Cluster:")
print(data['cluster'].value_counts().sort_index())
