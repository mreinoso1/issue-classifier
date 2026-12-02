import json
from pathlib import Path

import numpy as np
import torch
from model import (
    IssueClassifier,
    load_data,
    training_model,
)

root = Path(__file__).resolve().parents[3]
data = root / "data" / "processed"
results: list[dict] = []

def run(stage: str, units: list[int], p: float, lr: float, seed: int) -> dict:
    torch.manual_seed(seed)
    model = IssueClassifier(input_size, units, num_classes, p)
    tag = f"{stage}_u{'-'.join(map(str, units))}_p{p}_lr{lr}_s{seed}"
    path = model_dir_path / f"{tag}.pt"
    stats, _ = training_model(model, dl, epochs, X_val, y_val, patience, path, lr=lr)
    record = {"stage": stage, "hidden_units": units, "dropout": p,
              "lr": lr, "seed": seed, "path": str(path), **stats}
    results.append(record)
    return record

#--Train files loading--
path_train = data / "train_emb.npy"
X_train = np.load(path_train)
path_train = data / "y_train.npy"
y_train = np.load(path_train)
#--Validation files loading
path_val = data / "val_emb.npy"
X_val = np.load(path_val)
X_val = torch.tensor(X_val)
path_val = data / "y_val.npy"
y_val = np.load(path_val)
y_val = torch.tensor(y_val)

#Training model
torch.manual_seed(12)
batch_size = 32
dl = load_data(X_train,y_train,batch_size)
num_classes = 4
hidden_units = [[64],[128],[256,64],[256,128,64]]
input_size = 384

model_dir_path = root / "data" / "model"
model_dir_path.mkdir(parents=True, exist_ok=True)
epochs = 30
patience = 10
i = 1
name_model = "model_train_"
f1_scores = []
p = 0.0
for unit in hidden_units:
    record = run(name_model,unit,p,lr=1e-3,seed=12)
    f1_scores.append(record["f1_score"])
    
ind_best_f1 = np.argmax(f1_scores)

#--Training best model with dropout--
dropouts = [0.3,0.5]
models_dropout = []
best_unit = hidden_units[ind_best_f1]
print(f"Best units: {ind_best_f1} \nF1 score: {f1_scores[ind_best_f1]}")
for p in dropouts:
    models_dropout.append(IssueClassifier(input_size,best_unit,num_classes,p))

f1_scores_best_drop = []
name_model = "drop_model"

for p in dropouts:
    record = run(name_model,unit,p,lr=1e-3,seed=12)
    f1_scores_best_drop.append(record["f1_score"])
    

dropouts.append(0.0)
f1_scores_best_drop.append(f1_scores[ind_best_f1])
ind_best_drop = np.argmax(f1_scores_best_drop)

#--Training with different learning rates--
learning_rates = [3e-4,1e-2]
best_droput_index = np.argmax(f1_scores_best_drop)
print(f"Best dropout: {dropouts[ind_best_drop]} \nF1 score: {f1_scores_best_drop[ind_best_drop]}")
best_p = dropouts[best_droput_index]

f1_scores_best_lr = []
name_model = "lr_model"
for lr in learning_rates:
    record = run(name_model,unit,p,lr=lr,seed=12)
    f1_scores_best_lr.append(record["f1_score"])

learning_rates.append(1e-3)
f1_scores_best_lr.append(f1_scores_best_drop[ind_best_drop])
values,two_index = torch.topk(torch.tensor(f1_scores_best_lr), k=2)
top_two_lr = [learning_rates[idx] for idx in two_index]
print(f"Top two LR: {top_two_lr} \nF1_scores {values}")

#------Training different seeds------
seeds = [15,20,22]
i = 0
f1_lr_aux = []

j = 0
for lr in top_two_lr:
    f1_lr_seed = []
    for seed in seeds:
        record = run(name_model,unit,p,lr=lr,seed=seed)
        f1_lr_seed.append(record["f1_score"])
    f1_lr_aux.append(f1_lr_seed)

best_f1_seed_index = 0
f1_lr = np.array(f1_lr_aux)
f1_lr_mean = f1_lr.mean(axis=1)
f1_lr_std = f1_lr.std(axis=1)

dict_seeds = {
    "seeds": seeds,
    "f1_mean_of_seeds": f1_lr_mean.tolist(),
    "f1_std_of_seeds": f1_lr_std.tolist()
}
path_results = root / "data" / "results"
path_results.mkdir(parents=True,exist_ok=True)
aux = path_results / "results.json"
with open(aux,"w",encoding="utf-8") as file:
    json.dump(results,file,indent=4)

aux = path_results / "final_avg_std.json"
with open(aux,"w",encoding="utf-8") as file:
    json.dump(dict_seeds,file,indent=4)