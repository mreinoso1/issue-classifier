import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch import nn

from issue_classifier.model.model import IssueClassifier, evaluate

#Loading files
root = Path(__file__).resolve().parents[1]
processed_path = root / "data" / "processed"
path_train = processed_path / "test_emb.npy"
X_test = np.load(path_train)
path_train = processed_path / "y_test.npy"
y_test = np.load(path_train)

path_json = root / "reports" / "metrics" / "results.json"
figures_dir = root / "reports" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)
with open(path_json, "r", encoding="utf-8") as file:
    results = json.load(file)

#Find best model
max_f1 = -1.0
path_best_f1 = ""
h_unit = [64]
p = 0.0
lr = 1e-3
loss_train_hist = None
loss_valid_hist = None
for metric in results:
    if metric["hidden_units"] == h_unit and metric["dropout"] == p and metric["lr"] == lr:
        aux_f1 = metric["f1_score"]
        if aux_f1 > max_f1:
            path_best_f1 = metric["path"]
            loss_train_hist = metric["loss_epoch_mean"]
            loss_valid_hist = metric["loss_hist_valid"]

if path_best_f1 == "" and loss_train_hist is None and loss_valid_hist is None:
    raise ValueError("There was no model with hidden units = [64], dropout = 0.0 and learning rate = 1e-3")

#Load weights of best f1 model
model = IssueClassifier(384,h_unit,4,p)
state_dict = torch.load(path_best_f1, weights_only=True)
model.load_state_dict(state_dict)

loss_fn = nn.CrossEntropyLoss()
X_tensor = torch.tensor(X_test)
y_tensor = torch.tensor(y_test)
score,loss,pred = evaluate(model, X_tensor, y_tensor,loss_fn=loss_fn)
score_class = f1_score(y_test,pred,average=None, zero_division=0)

#Confusion Matrix
cm = confusion_matrix(y_test,pred)
names_feat = ["feature","bug","doc","question"]

disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels= names_feat)
disp.plot()
plt.title("Confusion Matrix - IssueClassifier")
plt.tight_layout()
plt.savefig(figures_dir / "confusion_matrix_test.png")
plt.show()

#Save metrics:
#Saving baselines stats
baselines = {
    "f1_score_macro": score,
    "f1_score_class": score_class.tolist(),
}
direc = root / "reports" / "metrics"
direc.mkdir(parents=True,exist_ok=True)
direc = direc / "test_results.json"
with open(direc, "w", encoding="utf-8") as file:
    json.dump(baselines,file,indent=4)
