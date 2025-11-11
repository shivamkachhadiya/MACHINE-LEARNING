import pandas as pd
import numpy as np

df = pd.read_csv("dataset/naive_website_dataset.csv")

for col in ["Animation_Complexity", "Interactive_Features", "HTML_CSS_Quality", "Multimedia_Tools"]:
    df[col] = pd.factorize(df[col])[0]

x = df.drop("Project_Success", axis=1).values
y = df["Project_Success"].values

split = int(0.75 * len(x))
xtrain, xtest = x[:split], x[split:]
ytrain, ytest = y[:split], y[split:]

classes = np.unique(ytrain)
priors = {c: np.mean(ytrain==c) for c in classes}
stats = {c: (xtrain[ytrain==c].mean(axis=0), xtrain[ytrain==c].var(axis=0)) for c in classes}

def gaussian(x, mean, var):
    var += 1e-6
    return np.exp(-0.5 * ((x - mean)**2) / var) / np.sqrt(2 * np.pi * var)

def naive(rows):
    pred = []
    for row in rows:
        score = {}
        for c in classes:
            mean, var = stats[c]
            score[c] = np.prod(gaussian(row, mean, var)) * priors[c]
        pred.append(max(score, key=score.get))
    return np.array(pred)

ypred = naive(xtest)
print(ypred)