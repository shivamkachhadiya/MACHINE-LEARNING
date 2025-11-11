import pandas as pd
import numpy as np

df = pd.read_csv("dataset/lr_student_performance_dataset.csv")

x = df[["previous_academic_score", "previous_academic_score_2"]].values
y = df["previous_academic_score_3"].values
x1 = np.c_[np.ones(x.shape[0]), x]
beta = np.linalg.inv(x1.T @ x1) @ x1.T @ y
yPred = x1 @ beta

print(beta)