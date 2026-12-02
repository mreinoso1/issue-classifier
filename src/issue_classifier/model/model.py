from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class IssueClassifier(nn.Module):
    def __init__(self,input_size:int,hidden_units:list[int],num_classes:int,dropout:float = 0.0):
        super().__init__()
        all_layers:list[nn.Module]=[]
        for hidden_unit in hidden_units:
            layer = nn.Linear(input_size,hidden_unit)
            all_layers.append(layer)
            all_layers.append(nn.ReLU())
            all_layers.append(nn.Dropout(p=dropout))
            input_size = hidden_unit
        
        all_layers.append(nn.Linear(hidden_units[-1],num_classes))
        self.model = nn.Sequential(*all_layers)

    def forward(self,x):
        x = self.model(x)
        return x


def training_model(
    model: IssueClassifier,
    train_dl: DataLoader,
    num_epoch: int,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    patience: int,
    path: Path,
    lr: float = 1e-3,
     
) -> tuple[dict[str, object], IssueClassifier]:
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr)
    best_loss = float('inf')
    loss_hist_valid=[]
    loss_hist_train_mean=[]
    loss_hist_train=[]
    accuracy_hist_valid = []
    stats= {
        "best_loss": 0.0,
        "learning_rate": 0.0,
        "f1_score": 0.0,
        "loss_epoch_mean": [],
        "loss_hist_valid": []
    }
    best_loss_f1 = 0.0

    for epoch in range(num_epoch):
        model.train()
        loss_epoch_train = []
        for x_batch, y_batch in train_dl:
            pred = model(x_batch)
            loss = loss_fn(pred,y_batch)
            loss.backward() #Calculates the gradients
            optimizer.step() #Updates the weights
            optimizer.zero_grad() #Resets the grad to zero
            loss_hist_train.append(loss.item())
            loss_epoch_train.append(loss.item())

        model.eval()
        with torch.no_grad():
            score, loss,pred = evaluate(model,x_val,y_val,loss_fn)
            loss_hist_valid.append(loss)
            acc = (pred == y_val).float()
            accuracy_hist_valid.append(acc.mean().item())

        print(f"Epoch {epoch} | Val loss: {loss_hist_valid[epoch]:.4f} | Val acc {accuracy_hist_valid[epoch]:.4f}")

        #Early stopping
        if loss_hist_valid[-1] < best_loss:
            best_loss = loss_hist_valid[-1]
            best_loss_f1 = score
            counter = 0
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(), path)
        else:
            counter +=1
            print(f"Does not improve: {counter}/{patience}")
            if counter >= patience:
                print(f"Early stop activated: {patience} epochs without improvement")
                break
        
        loss_hist_train_mean.append(np.mean(loss_epoch_train))
    model.load_state_dict(torch.load(path))

    stats["best_loss"] = best_loss
    stats["learning_rate"] = lr
    stats["f1_score"] = best_loss_f1
    stats["loss_epoch_mean"] = loss_hist_train_mean
    stats["loss_hist_valid"] = loss_hist_valid
    return stats, model

def load_data(
    train_emb: np.ndarray, 
    y_train: np.ndarray, 
    batch_size: int
    ) -> DataLoader:
    X_train_tensor = torch.tensor(train_emb, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    
    train_dataset = TensorDataset(X_train_tensor,y_train_tensor)
    train_dl = DataLoader(dataset=train_dataset,batch_size=batch_size,shuffle=True)
    return train_dl

def evaluate(
    model:nn.Module, 
    X:torch.Tensor, 
    y:torch.Tensor,
    loss_fn)->tuple[float,float,torch.Tensor]:
    """
    Returns the F1 score, the loss number and the predictions, in that order
    """
    model.eval()
    with torch.no_grad():
        ans = model(X)
        loss = loss_fn(ans,y)
        pred = torch.argmax(ans, dim=1)
        score = f1_score(y,pred, average="macro",zero_division=0)

    return score, loss.item(), pred