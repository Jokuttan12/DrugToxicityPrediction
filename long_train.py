import argparse
import torch
from tox21_loader import load_tox21
from model import GINEModel
from utils import masked_bce_loss, compute_roc_auc


def mean_auc(aucs):
    vals = [a for a in aucs if a is not None]
    if len(vals) == 0:
        return None
    return sum(vals) / len(vals)


def train_epoch(model, loader, optim, device, pos_weight=None):
    model.train()
    total_loss = 0.0
    n = 0
    for batch in loader:
        batch = batch.to(device)
        optim.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = masked_bce_loss(out, batch.y, pos_weight=pos_weight)
        # guard against non-finite loss
        if not torch.isfinite(loss):
            print(f"Warning: non-finite loss encountered; skipping batch. loss={loss}")
            continue
        loss.backward()
        optim.step()
        total_loss += loss.item() * batch.num_graphs
        n += batch.num_graphs
    return total_loss / (n + 1e-8)


def evaluate(model, loader, device):
    model.eval()
    ys, ys_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            ys.append(batch.y)
            ys_pred.append(torch.sigmoid(out))
    y = torch.cat(ys, dim=0)
    yp = torch.cat(ys_pred, dim=0)
    return compute_roc_auc(y, yp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--num-layers', type=int, default=3)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--use-attention', action='store_true')
    parser.add_argument('--save', type=str, default='best_model.pt')
    args = parser.parse_args()

    device = torch.device('cpu')
    # set random seeds for reproducibility
    if args.seed is not None:
        import random
        import numpy as np
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
    loaders = load_tox21(batch_size=args.batch_size)
    dataset = loaders['dataset']
    sample = dataset[0]
    in_channels = sample.x.shape[1]
    num_tasks = sample.y.shape[1]

    model = GINEModel(in_channels, hidden_dim=args.hidden_dim, num_layers=args.num_layers, num_tasks=num_tasks, edge_dim=(sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') and sample.edge_attr is not None else None), use_attention=args.use_attention)
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=5)

    # compute pos_weight per task from training set
    train_ds = loaders['train'].dataset
    labels = []
    for d in train_ds:
        labels.append(d.y)
    labels = torch.cat(labels, dim=0).float()
    # mask invalid
    mask = (~torch.isnan(labels)) & (labels != -1)
    pos = ((labels == 1) & mask).sum(dim=0).float()
    neg = ((labels == 0) & mask).sum(dim=0).float()
    pos_weight = torch.ones_like(pos)
    with torch.no_grad():
        pos_weight = torch.where(pos > 0, neg / (pos + 1e-8), torch.ones_like(pos))
        # clip extreme weights for stability
        pos_weight = pos_weight.clamp(min=0.1, max=10.0)

    best_val = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders['train'], optim, device, pos_weight=pos_weight.to(device))
        val_aucs = evaluate(model, loaders['val'], device)
        val_mean = mean_auc(val_aucs)
        print(f'Epoch {epoch} Loss {loss:.4f} Val mean AUC {val_mean}')
        if val_mean is not None and val_mean > best_val:
            best_val = val_mean
            best_state = model.state_dict()
        # step scheduler
        if val_mean is not None:
            scheduler.step(val_mean)

    if best_state is not None:
        torch.save({'state_dict': best_state, 'params': vars(args), 'best_val': best_val}, args.save)
        print('Saved best model to', args.save, 'best_val', best_val)
        # load best and evaluate test
        model.load_state_dict(best_state)
        test_aucs = evaluate(model, loaders['test'], device)
        test_mean = mean_auc(test_aucs)
        print('Test mean AUC:', test_mean)
    else:
        print('No valid best model found')


if __name__ == '__main__':
    main()
