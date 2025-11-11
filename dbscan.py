import pandas as pd
import numpy as np

df = pd.read_csv("dataset/dbscan_construction_dataset.csv")
for col in ["ConstructionMethod"]:
    df[col] = pd.factorize(df[col])[0]

x = df[['TotalCost','DurationDays','LaborHours','MaterialCostPercent','Floors','SafetyIncidents','ConstructionMethod','SiteComplexity','WeatherDelays','EnergyEfficiency']].values.astype(float)
x = (x - x.mean(axis=0)) / x.std(axis=0)

epsilon = 1.5
minPoints = 5

labels = np.full(x.shape[0], -1)
cluster = 0

for i in range(len(x)):
    if(labels[i] != -1):
        continue

    neighbor = [j for j in range(len(x)) if np.linalg.norm(x[i]-x[j]) <= epsilon]
    if len(neighbor) < minPoints:
        labels[i] = -1
        continue

    labels[i] = cluster

    seeds = set(neighbor)
    seeds.discard(i)

    while seeds:
        current = seeds.pop()
        if labels[current] == -1:
            labels[current] = cluster
        if labels[current] != -1:
            continue
        labels[current] = cluster
        currentNeighbor = [j for j in range(len(x)) if np.linalg.norm(x[current]-x[j]) <= epsilon]
        if len(currentNeighbor) >= minPoints:
            seeds.update(currentNeighbor)
    
    cluster += 1

df["Cluster"] = labels
print(df[['ProjectID','Cluster']])