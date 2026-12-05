import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from torch import nn

from issue_classifier.model.model import (
    IssueClassifier,
    evaluate,
)

root = Path(__file__).resolve().parents[1]
path_json = root / "reports" / "metrics" / "results.json"
figures_dir = root / "reports" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)
processed_path = root / "data" / "processed"
#--Validation files loading
path_val = processed_path / "val_emb.npy"
X_val = np.load(path_val)
X_val = torch.tensor(X_val)
path_val = processed_path / "y_val.npy"
y_val = np.load(path_val)
y_val = torch.tensor(y_val)

with open(path_json, "r", encoding="utf-8") as file:
    results = json.load(file)

max_f1 = -1.0
path_best_f1 = ""
h_unit = [64]
p = 0.0
lr = 1e-3
for metric in results:
    if metric["hidden_units"] == h_unit and metric["dropout"] == p and metric["lr"] == lr:
        aux_f1 = metric["f1_score"]
        if aux_f1 > max_f1:
            path_best_f1 = metric["path"]

if path_best_f1 == "":
    raise ValueError("There was no model with hidden units = [64], dropout = 0.0 and learning rate = 1e-3")
#Load weights of best f1 model
model = IssueClassifier(384,h_unit,4,p)
state_dict = torch.load(path_best_f1, weights_only=True)
model.load_state_dict(state_dict)

loss_fn = nn.CrossEntropyLoss()
_,_,pred = evaluate(model, X_val, y_val,loss_fn=loss_fn)
cm = confusion_matrix(y_val,pred)
names_feat = ["feature","bug","doc","question"]
print(classification_report(y_val,pred,labels=[0,1,2,3], target_names=names_feat))

#Display Confusion Matrix
disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels= names_feat)
disp.plot()
plt.title("Confusion Matrix - IssueClassifier")
plt.tight_layout()
plt.savefig(figures_dir / "confusion_matrix_val.png")
plt.show()
