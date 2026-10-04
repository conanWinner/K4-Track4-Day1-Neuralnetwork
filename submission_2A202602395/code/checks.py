"""Các kiểm tra hợp đồng metric, loss và clipping trước khi chạy thí nghiệm dài."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from train import macro_f1_from_confusion, compute_loss, evaluate
from optimizer import clip_gradients


def check_contracts(device):
    y=torch.tensor([0,1,2,3,4,5,6,0,1,2],device=device)
    logits=torch.tensor([[3 if j==(i*3)%7 else -1 for j in range(7)] for i in range(10)],
                        dtype=torch.float32,device=device)
    pred=logits.argmax(1).cpu().numpy()
    truth=y.cpu().numpy()
    cm=confusion_matrix(truth,pred,labels=range(7))
    expected=f1_score(truth,pred,average='macro',labels=range(7),zero_division=0)
    assert abs(macro_f1_from_confusion(cm)-expected)<1e-12
    # Batch cuối nhỏ để phát hiện cộng loss không đúng trọng số theo số mẫu.
    result=evaluate(torch.nn.Identity(),logits,y,batch_size=4)
    assert abs(result['loss']-F.cross_entropy(logits,y).item())<1e-6
    assert abs(result['acc']-accuracy_score(truth,pred))<1e-12
    assert abs(result['macro_f1']-expected)<1e-12
    assert torch.allclose(compute_loss(logits,y,'mse'),F.mse_loss(logits,F.one_hot(y,7).float()))
    p=torch.nn.Parameter(torch.zeros(2,device=device));p.grad=torch.tensor([6.,8.],device=device)
    assert abs(clip_gradients([p],None)-10)<1e-6
    assert torch.allclose(p.grad,torch.tensor([6.,8.],device=device))
    assert abs(clip_gradients([p],2)-10)<1e-6
    assert abs(p.grad.norm().item()-2)<1e-5
    print('Hợp đồng macro-F1, accuracy, loss theo lô, MSE và norm trước clip: đạt kiểm tra.')
