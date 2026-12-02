import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

root = Path(__file__).resolve().parents[1]
data = root / "data" / "processed"
#--Train files loading--
path_train = data / "train_emb.npy"
X_train = np.load(path_train)
path_train = data / "y_train.npy"
y_train = np.load(path_train)
#--Validation files loading
path_val = data / "val_emb.npy"
X_val = np.load(path_val)
path_val = data / "y_val.npy"
y_val = np.load(path_val)

#Dummy Classifier
dummy_clf = DummyClassifier(strategy="most_frequent")
dummy_clf.fit(X_train,y_train)
predict = dummy_clf.predict(X_val)
f1_score_dummy_clf = f1_score(y_val,predict,average = "macro", zero_division = 0)

#Logistic Regression with 3 different C
diff_C = [0.1,1,10]
f1_scores = []
for C in diff_C:
    model = LogisticRegression(random_state = 12, C = C, max_iter=1000)
    model.fit(X_train,y_train)
    pred = model.predict(X_val)
    score = f1_score(y_val,pred, average = "macro", zero_division = 0)
    f1_scores.append(score)

best_C = diff_C[np.argmax(f1_scores)]

#Logistic Regression with best C
model = LogisticRegression(random_state = 12, C = best_C, max_iter=1000)
model.fit(X_train,y_train)
pred = model.predict(X_val)
score_macro = f1_score(y_val,pred, average = "macro", zero_division = 0)
score_per_class = f1_score(y_val,pred,average=None,zero_division = 0)
print(f"F1 Macro: {score_macro}")
print(f"F1 per Class: {score_per_class}")

baselines = {
    "f1_score_dummyclassifier": f1_score_dummy_clf,
    "f1_LR_macro": score_macro,
    "f1_LR_per_class": score_per_class.tolist(),
    "best_C": best_C
}
direc = root / "data" / "results" 
direc.mkdir(parents=True,exist_ok=True)
direc = direc / "baselines.json"
with open(direc, "w", encoding="utf-8") as file:
    json.dump(baselines,file,indent=4)