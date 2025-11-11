from sklearn.svm import SVC as svm
import numpy as np
import pandas as pd

df = pd.read_csv("dataset/svm_student_dataset.csv")
for col in ["Mental_Health_Status", "Family_Support"]:
    df[col] = pd.factorize(df[col])[0]

x = df.drop("Enrollment_Status", axis=1).values
y = df["Enrollment_Status"].values

split = int(0.75 * len(x))
xtrain, xtest = x[:split], x[split:]
ytrain, ytest = y[:split], y[split:]

model = svm(kernel="linear")
model.fit(xtrain, ytrain)
ypred = model.predict(xtest)

print(ypred, np.mean(ypred==ytest))