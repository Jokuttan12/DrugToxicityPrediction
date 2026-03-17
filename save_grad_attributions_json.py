import os
import json
import argparse
import torch
import numpy as np
from tox21_loader import load_tox21
from model import GINEModel


def compute_and_save_json(ckpt, out_dir, device='cpu', target=0):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device)
    loaders = load_tox21(batch_size=1)
    test_loader = loaders['test']

    # infer model shape from dataset
    dataset = loaders['dataset']
    sample0 = dataset[0]
    in_channels = sample0.x.shape[1]
    num_tasks = sample0.y.shape[1]
    edge_dim = (sample0.edge_attr.shape[1] if hasattr(sample0, 'edge_attr') and sample0.edge_attr is not None else None)

    model = GINEModel(in_channels, hidden_dim=128, num_layers=3, num_tasks=num_tasks, edge_dim=edge_dim, use_attention=True)
    ckpt_obj = torch.load(ckpt, map_location=device)
    if isinstance(ckpt_obj, dict) and 'state_dict' in ckpt_obj:
        model.load_state_dict(ckpt_obj['state_dict'])
    else:
        model.load_state_dict(ckpt_obj)
    model.to(device)
    model.eval()

    summary = []
    count = 0
    for i, batch in enumerate(test_loader):
        # handle both batched and single graph objects
        data = batch
        x = data.x.float().to(device).detach().clone().requires_grad_(True)
        edge_index = data.edge_index.to(device)
        edge_attr = getattr(data, 'edge_attr', None)
        ea = edge_attr.to(device).float() if edge_attr is not None else None
        batch_idx = getattr(data, 'batch', torch.zeros(x.shape[0], dtype=torch.long)).to(device)

        # forward/backprop for node grads
        out = model(x, edge_index, ea, batch_idx)
        # pick first graph in batch (batch_size=1 expected)
        score = out[0, target]
        model.zero_grad()
        if x.grad is not None:
            x.grad.zero_()
        score.backward(retain_graph=False)
        node_imp = x.grad.abs().sum(dim=1) if x.grad is not None else torch.zeros(x.shape[0], device=x.device)
        node_mask = node_imp.detach().cpu().numpy().tolist()

        # edge importance
        if ea is not None:
            eag = ea.clone().detach().requires_grad_(True)
            out2 = model(x.detach(), edge_index, eag, batch_idx)
            score2 = out2[0, target]
            model.zero_grad()
            if eag.grad is not None:
                eag.grad.zero_()
            score2.backward()
            if eag.grad is not None:
                edge_mask = eag.grad.abs().sum(dim=1).detach().cpu().numpy().tolist()
            else:
                src = edge_index[0].cpu().long()
                dst = edge_index[1].cpu().long()
                edge_mask = (node_imp[src] + node_imp[dst]).detach().cpu().numpy().tolist()
        else:
            src = edge_index[0].cpu().long()
            dst = edge_index[1].cpu().long()
            edge_mask = (node_imp[src] + node_imp[dst]).detach().cpu().numpy().tolist()

        # save JSON for this sample
        fname = os.path.join(out_dir, f'sample_{i}.json')
        obj = {
            'index': i,
            'num_nodes': int(x.shape[0]),
            'num_edges': int(edge_index.shape[1]),
            'node_mask': node_mask,
            'edge_mask': edge_mask
        }
        with open(fname, 'w') as f:
            json.dump(obj, f)
        summary.append(fname)
        count += 1
        if count % 50 == 0:
            print(f'Processed {count} test samples')

    # save index
    idx_path = os.path.join(out_dir, 'index.json')
    with open(idx_path, 'w') as f:
        json.dump(summary, f)
    print('Saved', count, 'JSON attribution files to', out_dir)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='best_model_attention_50.pt')
    p.add_argument('--out_dir', default='grad_jsons')
    p.add_argument('--device', default='cpu')
    p.add_argument('--target', type=int, default=0)
    args = p.parse_args()
    compute_and_save_json(args.ckpt, args.out_dir, args.device, args.target)
