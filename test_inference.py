import argparse
import torch
import joblib
import numpy as np
from tox21_loader import load_tox21
from model import GINEModel
from torch_geometric.data import Batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='best_model_with_edges.pt')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--use-attention', action='store_true', help='set if the model uses attention (GAT)')
    parser.add_argument('--calibrators', type=str, default=None, help='path to calibrators.pkl produced by calibrate.py')
    args = parser.parse_args()

    device = torch.device(args.device)
    loaders = load_tox21(batch_size=1)
    dataset = loaders['dataset']

    if args.index < 0 or args.index >= len(dataset):
        print(f'Index out of range: 0..{len(dataset)-1}')
        return

    sample = dataset[args.index]
    in_channels = sample.x.shape[1]
    num_tasks = sample.y.shape[1]
    edge_dim = None
    if hasattr(sample, 'edge_attr') and sample.edge_attr is not None:
        try:
            edge_dim = sample.edge_attr.shape[1]
        except Exception:
            edge_dim = None

    model = GINEModel(in_channels, hidden_dim=128, num_layers=3, num_tasks=num_tasks, edge_dim=edge_dim, use_attention=args.use_attention)
    model.to(device)

    # load checkpoint
    ckpt = torch.load(args.model, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)

    # optional calibrators
    calibrators = None
    thresholds = None
    if args.calibrators is not None:
        data = joblib.load(args.calibrators)
        calibrators = data.get('calibrators', None)
        thresholds = data.get('thresholds', None)

    model.eval()
    batch = Batch.from_data_list([sample]).to(device)
    with torch.no_grad():
        logits = model(batch.x, batch.edge_index, getattr(batch, 'edge_attr', None), batch.batch)
        logits = logits.squeeze(0).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))

    print(f'Input dataset index: {args.index}')
            # load checkpoint
            ckpt = torch.load(args.model, map_location=device)
            if isinstance(ckpt, dict) and 'state_dict' in ckpt:
                model.load_state_dict(ckpt['state_dict'])
            else:
                model.load_state_dict(ckpt)

            model.eval()
            batch = Batch.from_data_list([sample]).to(device)
            with torch.no_grad():
                logits = model(batch.x, batch.edge_index, getattr(batch, 'edge_attr', None), batch.batch)
                logits = logits.squeeze(0).cpu().numpy()
                probs = 1.0 / (1.0 + np.exp(-logits))

            print(f'Input dataset index: {args.index}')
            if hasattr(sample, 'smiles'):
                print('SMILES:', sample.smiles)
            print('Per-task probabilities:')
            for i, (logit, prob) in enumerate(zip(logits.tolist(), probs.tolist())):
                print(f'  Task {i:02d}: raw={prob:.4f} ->', 'POS' if prob >= 0.5 else 'NEG')
