import torch
import numpy as np
from sklearn.metrics import roc_auc_score

def masked_bce_loss(pred, target, pos_weight=None):
    # target uses -1 for missing labels in MoleculeNet/Tox21 and may contain NaN
    target_f = target.float()
    mask = (~torch.isnan(target_f)) & (target_f != -1)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    # sanitize predictions: replace non-finite values and clamp logits
    pred = pred.clone()
    pred = torch.where(torch.isfinite(pred), pred, torch.zeros_like(pred))
    pred = pred.clamp(-30.0, 30.0)
    pred_valid = pred[mask]
    target_valid = target_f[mask]
    if pos_weight is not None:
        # sanitize pos_weight and ensure it's on the right device/dtype
        pw = pos_weight.clone().float()
        pw = torch.where(torch.isfinite(pw), pw, torch.ones_like(pw))
        pw = pw.clamp(0.1, 10.0).to(pred.device)
        # create a safe target where invalid entries are zero (they will be masked out)
        target_safe = target_f.clone()
        target_safe[~mask] = 0.0
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')
        loss_all = loss_fn(pred, target_safe)
        loss = loss_all[mask].mean()
    else:
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred_valid, target_valid)

    # final safeguard: if loss is non-finite, emit a diagnostic and return a finite loss
    if not torch.isfinite(loss):
        try:
            print("masked_bce_loss: non-finite loss; pred_valid stats min/max/mean:",
                  float(pred_valid.min()), float(pred_valid.max()), float(pred_valid.mean()))
        except Exception:
            pass
        # return a small finite loss to avoid breaking training loop
        return torch.tensor(1.0, device=pred.device)

    return loss

def compute_roc_auc(y_true, y_pred):
    # y_true: (N, T) with -1 for missing
    # y_pred: (N, T) logits or probabilities
    n_tasks = y_true.shape[1]
    aurocs = []
    for t in range(n_tasks):
        col = y_true[:, t].float()
        mask = (~torch.isnan(col)) & (col != -1)
        if mask.sum() == 0:
            aurocs.append(None)
            continue
        yt = col[mask]
        yp = y_pred[mask, t]
        # if only one class present, skip
        if len(torch.unique(yt)) < 2:
            aurocs.append(None)
            continue
        try:
            auc = roc_auc_score(yt.cpu().numpy(), yp.cpu().numpy())
        except Exception:
            auc = None
        aurocs.append(auc)
    return aurocs
