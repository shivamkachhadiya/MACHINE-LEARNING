import pandas as pd
import numpy as np

def knn(xtrain, ytrain, xtest, k):
    distances = np.sqrt(np.sum((xtrain-xtest)**2, axis=1))
    index = np.argsort(distances)[:k]
    nearLabel = ytrain[index]
    label, count = np.unique(nearLabel, return_counts=1)
    return label[np.argmax(count)]

df = pd.read_csv("dataset/knn_biochemical_dataset.csv")

for col in ["Substrate_type"]:
    df[col] = pd.factorize(df[col])[0]

x = df.drop("Enzyme_level", axis=1).values
y = df["Enzyme_level"].values
map = {label:i for i, label in enumerate(np.unique(y))}
y = np.array([map[i] for i in y])

split = int(0.75 * len(x))
xtrain, xtest = x[:split], x[split:]
ytrain, ytest = y[:split], y[split:]

yPred = np.array([knn(xtrain, ytrain, test, 5) for test in xtest])
print(yPred, np.mean(yPred == ytest))