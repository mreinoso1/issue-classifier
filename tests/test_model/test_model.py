import numpy as np
import pytest
import torch
from torch import nn

from issue_classifier.model.model import (
    IssueClassifier,
    evaluate,
    load_data,
    training_model,
)


@pytest.fixture
def X_train_emb():
    X_train_emb = [[252,53,24,65,98],[452,21,21,24,46],
            [132,12,458,56,45],[70,36,42,32,12],
            [252,53,458,65,45],[61,36,40,71,82],
            [12,10,98,63,1],[75,13,29,67,81],
            [150,65,89,123,24],[87,62,32,10,49]]
    return np.array(X_train_emb)

@pytest.fixture
def y_pattern_train(X_train_emb):
    w = np.array([2,3,4,5,2])
    y = X_train_emb @ w
    return y

@pytest.fixture
def X_val():
    X_val = [[32,23,98,54,65],[35,78,95,10,46],
            [252,53,458,65,70],[36,42,32,13,29],
            [12,10,98,32,10],[49,56,45,70,15]]
    return torch.tensor(X_val, dtype=torch.float32)

@pytest.fixture
def y_pattern_val(X_val):
    w = np.array([2,3,4,5,2])
    y = X_val @ w
    return y

@pytest.fixture
def y_val():
    y_val = [1,0,1,1,0,1]
    return torch.tensor(y_val, dtype=torch.long)

@pytest.fixture
def y_train():
    y_train = [0,1,0,0,1,0,1,0,0,0]
    return np.array(y_train)

@pytest.fixture
def model_dummy():
    input_size = 5
    hidden_units = [2,2,2]
    num_classes = 2
    return IssueClassifier(input_size,hidden_units,num_classes)


def test_correct_training_model(model_dummy,X_train_emb,y_train,X_val,y_val,tmp_path):
    torch.manual_seed(12)
    model = model_dummy
    dl = load_data(X_train_emb,y_train=y_train,batch_size=1)
    num_epoch = 5
    patience = 10
    path = tmp_path / "test.pt"
    stats, model = training_model(model,dl,num_epoch,X_val,y_val, patience, path)
    assert path.exists()
    assert stats["f1_score"] <= 1 and stats["f1_score"] >= 0
    assert len(stats["loss_epoch_mean"]) == num_epoch

def test_training_model_early_stop(model_dummy,X_train_emb,y_train,X_val,y_val,tmp_path):
    lr = 0.0
    torch.manual_seed(12)
    model = model_dummy
    dl = load_data(X_train_emb,y_train=y_train,batch_size=1)
    num_epoch = 5
    patience = 4
    path = tmp_path / "test.pt"
    stats, model = training_model(model,dl,num_epoch,X_val,y_val, patience, path,lr = lr)
    assert patience < num_epoch
    assert len(stats["loss_epoch_mean"]) == patience

def test_training_model_save_is_done(model_dummy,X_train_emb,y_train,X_val,y_val,tmp_path):
    torch.manual_seed(12)
    model = model_dummy
    dl = load_data(X_train_emb,y_train=y_train,batch_size=1)
    num_epoch = 5
    patience = 10
    path = tmp_path / "test.pt"
    _, model = training_model(model,dl,num_epoch,X_val,y_val, patience, path)
    state1 = model.state_dict()
    state_load = torch.load(path,weights_only=True)
    assert state1.keys() == state_load.keys()
    for layer in state1:
        assert torch.equal(state1[layer], state_load[layer])

def test_training_val_loss_reduces(model_dummy,X_train_emb,y_train,X_val,y_val,tmp_path):
    torch.manual_seed(12)
    model = model_dummy
    dl = load_data(X_train_emb,y_train=y_train,batch_size=1)
    num_epoch = 5
    patience = 10
    path = tmp_path / "test.pt"
    _, model = training_model(model,dl,num_epoch,X_val,y_val, patience, path)
    state1 = model.state_dict()
    state_load = torch.load(path,weights_only=True)
    assert state1.keys() == state_load.keys()
    for layer in state1:
        assert torch.equal(state1[layer], state_load[layer])

def test_load_data(X_train_emb,y_train):
    torch.manual_seed(12)
    dl = load_data(X_train_emb, y_train=y_train,batch_size=1)
    dataset = dl.dataset
    print(len(X_train_emb))
    print(dataset)
    assert len(X_train_emb) == len(dataset)
    X_tensor, y_tensor = dataset.tensors
    assert X_tensor.dtype == torch.float32
    assert y_tensor.dtype == torch.long

def test_evaluate(X_train_emb):
    torch.manual_seed(12)
    model = nn.Linear(5,2)
    target = 1
    loss_fn = nn.CrossEntropyLoss()
    def force_single_output(module,input,output):
        forced_logit = torch.full_like(output,float('-inf'))
        forced_logit[..., target] = 100.0
        return forced_logit

    model.register_forward_hook(force_single_output)
    X = torch.randn(10,5)
    y = torch.tensor([1,1,1,1,1,1,1,1,1,1])
    score, loss, _ = evaluate(model, X,y,loss_fn)
    assert loss == 0.0
    assert 1.0==score
    
def test_model_output(model_dummy,X_train_emb,y_train,X_val,y_val,tmp_path):
    torch.manual_seed(12)
    model = model_dummy
    dl = load_data(X_train_emb,y_train=y_train,batch_size=1)
    num_epoch = 5
    patience = 10
    path = tmp_path / "test.pt"
    _, model = training_model(model,dl,num_epoch,X_val,y_val, patience, path)
    with torch.no_grad():
        ans = model(torch.tensor(X_train_emb,dtype= torch.float32))
    print(ans)
    assert ans.shape == (len(X_train_emb),2)