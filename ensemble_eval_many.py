import glob
import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from tox21_loader import load_tox21
from model import GINEModel


def compute_aucs(y, p):
    n_tasks = y.shape[1]
    aucs = []
    for t in range(n_tasks):
        col = y[:, t]
        mask = (~np.isnan(col)) & (col != -1)
        if mask.sum() == 0:
            aucs.append(None)
            continue
        yt = col[mask].astype(int)
        yp = p[mask, t]
        if len(np.unique(yt)) < 2:
            aucs.append(None)
            continue
        try:
            a = roc_auc_score(yt, yp)
        except Exception:
            a = None
        aucs.append(a)
    return aucs


def mean_auc(aucs):
    vals = [a for a in aucs if a is not None]
    if len(vals) == 0:
        return None
    return sum(vals) / len(vals)


def load_model(path, in_channels, num_tasks, edge_dim, use_attention=False):
    model = GINEModel(in_channels, hidden_dim=128, num_layers=3, num_tasks=num_tasks, edge_dim=edge_dim, use_attention=use_attention)
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


def main(gine_pattern='best_model_gine_seed*.pt', att_pattern='best_model_att_seed*.pt'):
    loaders = load_tox21(batch_size=32)
    test_loader = loaders['test']
    dataset = loaders['dataset']
    sample = dataset[0]
    in_channels = sample.x.shape[1]
    num_tasks = sample.y.shape[1]
    edge_dim = (sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') and sample.edge_attr is not None else None)

    gine_paths = sorted(glob.glob(gine_pattern))
    att_paths = sorted(glob.glob(att_pattern))
    print('Found', len(gine_paths), 'GINE models and', len(att_paths), 'Attention models')

    # load all models
    models = []
    for p in gine_paths:
        models.append((load_model(p, in_channels, num_tasks, edge_dim, use_attention=False), p))
    for p in att_paths:
        models.append((load_model(p, in_channels, num_tasks, edge_dim, use_attention=True), p))

    logits_all = []
    ys = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to('cpu')
            batch_logits = []
            for m, _ in models:
                l = m(batch.x, batch.edge_index, getattr(batch, 'edge_attr', None), batch.batch)
                batch_logits.append(l.cpu().numpy())
            # shape: (n_models, batch_size, num_tasks)
            logits_all.append(np.stack(batch_logits, axis=0))
            ys.append(batch.y.cpu().float().numpy())

    # concat along dataset dimension
    logits_all = np.concatenate(logits_all, axis=1)  # (n_models, N, T)
    y_all = np.concatenate(ys, axis=0)

    # per-model probs and ensemble
    n_models = logits_all.shape[0]
    probs_models = 1.0 / (1.0 + np.exp(-logits_all))  # (n_models, N, T)
    probs_ens = np.mean(logits_all, axis=0)
    probs_ens = 1.0 / (1.0 + np.exp(-probs_ens))

    # report
    for i in range(n_models):
        aucs = compute_aucs(y_all, probs_models[i])
        print(f'Model {i} mean AUC:', mean_auc(aucs))
    ens_aucs = compute_aucs(y_all, probs_ens)
    print('Ensemble mean AUC:', mean_auc(ens_aucs))


if __name__ == '__main__':
    main()
