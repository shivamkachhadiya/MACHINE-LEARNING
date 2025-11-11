import pandas as pd
import numpy as np

df = pd.read_csv("dataset/knn_biochemical_dataset.csv")
for col in ["Substrate_type"]:
    df[col] = pd.factorize(df[col])[0]

x = df.drop("Enzyme_level", axis=1).values
y = df["Enzyme_level"].values
map = {label: i for i, label in enumerate(np.unique(y))}
y = np.array([map[i] for i in y])

split = int(0.75 * len(x))
xtrain, xtest = x[:split], x[split:]
ytrain, ytest = y[:split], y[split:]

def knn(xtrain, ytrain, xtest, k):
    distance = np.sqrt(np.sum((xtrain-xtest)**2, axis=1))
    index = np.argsort(distance)[:k]
    nearLabel = ytrain[index]
    label, count = np.unique(nearLabel, return_counts=True)
    return label[np.argmax(count)]

ypred = np.array([knn(xtrain, ytrain, test, 3) for test in xtest])
print(ypred)