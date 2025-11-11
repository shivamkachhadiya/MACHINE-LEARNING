import pandas as pd, math

def entropy(data, tgt):
    ent = 0
    classes = data[tgt].value_counts(normalize=True)
    for p in classes:
        ent -= p * math.log2(p)
    return ent

def gain(data, attr, tgt):
    totalEntropy = entropy(data, tgt)
    weightEntropy = 0
    for _, subset in data.groupby(attr):
        weightEntropy += len(subset) / len(data) * entropy(subset, tgt)
    return totalEntropy - weightEntropy

def tree(data, attrs, tgt):
    classes = data[tgt].unique()
    if len(classes) == 1:
        return classes[0]
    if not attrs:
        return classes.mode()[0]
    return max([(attr, gain(data, attr, tgt)) for attr in attrs], key=lambda x: x[1])[0]

dataset = pd.read_csv("dataset/id3_play_tennis_dataset.csv")
print(tree(dataset, list(dataset.columns[:-1]), dataset.columns[-1]))