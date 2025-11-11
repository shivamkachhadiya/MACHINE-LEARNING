import pandas as pd
import numpy as np

df = pd.read_csv("dataset/kmeans_cricket_dataset.csv")
for col in ["PlayerID", "FieldingEfficiency"]:
    df[col] = pd.factorize(df[col])[0]
df.fillna(df.mean(numeric_only=1), inplace=True)

features = ['BattingAverage', 'StrikeRate', 'BoundariesPerMatch', 'TotalRuns', 'BowlingAverage', 'EconomyRate', 'WicketsTaken', 'DotBallPercentage', 'FieldingEfficiency', 'MatchImpactScore']
x = df[features].values.astype(float)
x = (x - x.mean(axis=0)) / x.std(axis=0)

k = 3
row, col = x.shape
np.random.seed(50)
centroids = x[np.random.choice(row, k, replace=0)]

for i in range(100):
    distances = np.linalg.norm(x[:, np.newaxis]-centroids, axis=2)
    labels = np.argmin(distances, axis=1)
    newCentroids = np.array([x[labels == i].mean(axis=0) for i in range(k)])
    if np.allclose(centroids, newCentroids):
        break
    centroids = newCentroids

df["Cluster"] = labels
print(df[['PlayerID', 'Cluster']])