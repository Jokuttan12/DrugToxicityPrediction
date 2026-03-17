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


def main(model1_path='best_model_with_edges.pt', model2_path='best_model_attention_50.pt'):
    loaders = load_tox21(batch_size=32)
    test_loader = loaders['test']
    dataset = loaders['dataset']
    sample = dataset[0]
    in_channels = sample.x.shape[1]
    num_tasks = sample.y.shape[1]
    edge_dim = (sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') and sample.edge_attr is not None else None)

    m1 = load_model(model1_path, in_channels, num_tasks, edge_dim, use_attention=False)
    m2 = load_model(model2_path, in_channels, num_tasks, edge_dim, use_attention=True)

    logits1 = []
    logits2 = []
    ys = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to('cpu')
            l1 = m1(batch.x, batch.edge_index, getattr(batch, 'edge_attr', None), batch.batch)
            l2 = m2(batch.x, batch.edge_index, getattr(batch, 'edge_attr', None), batch.batch)
            logits1.append(l1.cpu())
            logits2.append(l2.cpu())
            ys.append(batch.y.cpu().float())

    logits1 = torch.cat(logits1, dim=0).numpy()
    logits2 = torch.cat(logits2, dim=0).numpy()
    y_all = torch.cat(ys, dim=0).numpy()

    probs1 = 1.0 / (1.0 + np.exp(-logits1))
    probs2 = 1.0 / (1.0 + np.exp(-logits2))
    probs_ens = (logits1 + logits2) / 2.0
    probs_ens = 1.0 / (1.0 + np.exp(-probs_ens))

    aucs1 = compute_aucs(y_all, probs1)
    aucs2 = compute_aucs(y_all, probs2)
    aucs_ens = compute_aucs(y_all, probs_ens)

    print('Model1 (GINE) mean AUC:', mean_auc(aucs1))
    print('Model2 (Attention) mean AUC:', mean_auc(aucs2))
    print('Ensemble mean AUC:', mean_auc(aucs_ens))
    print('\nPer-task AUCs (m1, m2, ensemble):')
    for i, (a1, a2, ae) in enumerate(zip(aucs1, aucs2, aucs_ens)):
        print(f'Task {i:02d}: {a1} {a2} {ae}')


if __name__ == '__main__':
    main()
