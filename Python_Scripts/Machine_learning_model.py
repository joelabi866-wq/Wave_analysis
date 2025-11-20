import joblib  
import pandas as pd
import numpy as np
import cv2
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import adjusted_rand_score
import os

stat_folder = "/Users/joelabishek/Documents/Waves Analysis/Statistical_features"
input_file = os.path.join(stat_folder, "merged_statistical_features.csv")
df = pd.read_csv(input_file)

print(df.isnull().sum())

columns_to_remove = ["Frame","frame.1","video","frame"]  
df = df.drop(columns=columns_to_remove, errors='ignore')

df.fillna(df.mean(), inplace=True)
print("Missing values handled")

scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df)

df_scaled = pd.DataFrame(df_scaled, columns=df.columns)
print("Features scaled (0-1)")

output_file = os.path.join(stat_folder, "preprocessed_features.csv")
df_scaled.to_csv(output_file, index=False)

print(" Data preprocessing completed. Ready for clustering or ML models.")

# k_MEANS:
kmeans = KMeans(n_clusters=3, random_state=42)  
clusters = kmeans.fit_predict(df_scaled)        

df_scaled['Cluster'] = clusters

plt.scatter(df_scaled.iloc[:,0], df_scaled.iloc[:,1], c=clusters)
plt.show()

#DBSCAN:
dbscan = DBSCAN(eps=0.5, min_samples=5)
clusters = dbscan.fit_predict(df_scaled)

df_scaled['DBSCAN_Cluster'] = clusters

#PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(df_scaled.drop(columns=['Cluster', 'DBSCAN_Cluster'], errors='ignore'))

plt.scatter(pca_result[:,0], pca_result[:,1], c=df_scaled['Cluster'])
plt.show()

#t-SNE
tsne = TSNE(n_components=2, random_state=42)
tsne_result = tsne.fit_transform(df_scaled.drop(columns=['Cluster', 'DBSCAN_Cluster'], errors='ignore'))

plt.scatter(tsne_result[:,0], tsne_result[:,1], c=df_scaled['Cluster'])
plt.show()

#CORRELATION
corr = df_scaled.corr()
sns.heatmap(corr, annot=True, fmt=".2f")
plt.show()

#HISTOGRAM
df_scaled.hist(figsize=(12,8))
plt.show()

output = os.path.join(stat_folder, "Clustered_features.csv")
df_scaled.to_csv(output, index=False)

# Features
X = df_scaled.drop(columns=['Cluster', 'DBSCAN_Cluster'])
y = df_scaled['Cluster'] 

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predictions
y_pred = rf.predict(X_test)

print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")

ari = adjusted_rand_score(y_test, y_pred)
print(f"Adjusted Rand Index: {ari:.2f}")

model_path = os.path.join(stat_folder, "random_forest_cluster_model.pkl")
joblib.dump(rf, model_path)
print(f"Random Forest model saved at: {model_path}")

print(" Clustering completed and results saved!")