import os
import time
import torch
import numpy as np
from torch import nn
try:
    from torch_geometric.nn import GNNExplainer
except Exception:
    try:
        from torch_geometric.nn.models import GNNExplainer
    except Exception:
        try:
            from torch_geometric.explain import GNNExplainer
        except Exception:
            raise
from tox21_loader import load_tox21
from model import GINEModel


class ModelWrapper(nn.Module):
    def __init__(self, model, edge_attr, batch):
        super().__init__()
        self.model = model
        self.edge_attr = edge_attr
        self.batch = batch

    def forward(self, x, edge_index):
        return self.model(x, edge_index, self.edge_attr, self.batch)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def benchmark_model(model, loader, runs=20):
    # run a few warmups
    model.eval()
    times = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= runs:
                break
            t0 = time.time()
            out = model(batch.x, batch.edge_index, getattr(batch, 'edge_attr', None), batch.batch)
            t1 = time.time()
            times.append((t1 - t0) / batch.num_graphs)
    return float(np.mean(times)), float(np.std(times))


def explain_sample(ckpt_path, index=0, device='cpu'):
    device = torch.device(device)
    loaders = load_tox21(batch_size=1)
    dataset = loaders['dataset']
    sample = dataset[index]
    in_channels = sample.x.shape[1]
    num_tasks = sample.y.shape[1]
    edge_dim = (sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') and sample.edge_attr is not None else None)

    model = GINEModel(in_channels, hidden_dim=128, num_layers=3, num_tasks=num_tasks, edge_dim=edge_dim, use_attention=True)
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    # wrapper so explainer can call model(x, edge_index)
    batch = torch.zeros(sample.x.shape[0], dtype=torch.long)
    edge_attr = getattr(sample, 'edge_attr', None)
    wrapper = ModelWrapper(model, edge_attr.to(device).float() if edge_attr is not None else None, batch.to(device))

    # instantiate explainer with flexible signature across PyG versions
    try:
        explainer = GNNExplainer(wrapper, epochs=200)
    except TypeError:
        try:
            explainer = GNNExplainer(wrapper, 200)
        except TypeError:
            try:
                explainer = GNNExplainer(model=wrapper, epochs=200)
            except Exception:
                explainer = GNNExplainer(wrapper)

    x = sample.x.to(device).float()
    edge_index = sample.edge_index.to(device)
    # some GNNExplainer variants require connecting a model/config first
    if hasattr(GNNExplainer, 'connect') or hasattr(explainer, 'connect'):
        try:
            explainer.connect(model=wrapper)
        except Exception:
            try:
                explainer.connect(wrapper)
            except Exception:
                pass

    # attempt library explainer; if it fails, fall back to gradient-based attributions
    try:
        # call explainer using whichever API is present
        res = None
        if hasattr(explainer, 'explain_graph'):
            try:
                res = explainer.explain_graph(x, edge_index, target=0)
            except TypeError:
                res = explainer.explain_graph(x, edge_index)
        elif hasattr(explainer, 'explain'):
            try:
                res = explainer.explain(x, edge_index, target=0)
            except TypeError:
                res = explainer.explain(x, edge_index)
        elif callable(explainer):
            # some GNNExplainer variants expect (model, x, edge_index)
            try:
                res = explainer(wrapper, x, edge_index, target=0)
            except TypeError:
                try:
                    res = explainer(model=wrapper, x=x, edge_index=edge_index, target=0)
                except TypeError:
                    try:
                        res = explainer(x, edge_index, target=0)
                    except TypeError:
                        res = explainer(x=x, edge_index=edge_index, target=0)
        elif hasattr(explainer, 'get_explanation_for_graph'):
            res = explainer.get_explanation_for_graph(x, edge_index)
        else:
            raise RuntimeError('No supported explain method found on explainer')

        if isinstance(res, tuple) and len(res) == 2:
            node_mask, edge_mask = res
        elif hasattr(res, 'node_mask') and hasattr(res, 'edge_mask'):
            node_mask = res.node_mask
            edge_mask = res.edge_mask
        elif hasattr(res, 'mask'):
            edge_mask = res.mask
            node_mask = getattr(res, 'node_mask', torch.ones(x.shape[0], device=x.device))
        else:
            # fallback: all-ones
            node_mask = torch.ones(x.shape[0], device=x.device)
            edge_mask = torch.ones(edge_index.shape[1], device=x.device)

        # move masks to cpu numpy
        node_mask = node_mask.detach().cpu().numpy() if hasattr(node_mask, 'detach') else np.array(node_mask)
        edge_mask = edge_mask.detach().cpu().numpy() if hasattr(edge_mask, 'detach') else np.array(edge_mask)
    except Exception:
        # gradient-based fallback: use absolute gradients of output wrt node features
        print('Library GNNExplainer failed; using gradient-based fallback for attributions')
        model.eval()
        xg = x.clone().detach().requires_grad_(True)
        ea = edge_attr.to(device).float() if edge_attr is not None else None
        out = model(xg, edge_index, ea, batch.to(device))
        # out shape: [1, num_tasks]
        target_score = out[0, 0]
        model.zero_grad()
        if xg.grad is not None:
            xg.grad.zero_()
        target_score.backward(retain_graph=False)
        node_imp = xg.grad.abs().sum(dim=1)
        node_mask = node_imp.detach().cpu().numpy()
        if edge_attr is not None:
            # approximate edge importance via gradients of edge_attr
            eag = ea.clone().detach().requires_grad_(True)
            out2 = model(x, edge_index, eag, batch.to(device))
            score2 = out2[0, 0]
            model.zero_grad()
            if eag.grad is not None:
                eag.grad.zero_()
            score2.backward()
            if eag.grad is not None:
                edge_mask = eag.grad.abs().sum(dim=1).detach().cpu().numpy()
            else:
                src = edge_index[0].long()
                dst = edge_index[1].long()
                edge_mask = (node_imp[src] + node_imp[dst]).detach().cpu().numpy()
        else:
            # edge importance as sum of endpoint node importances
            src = edge_index[0].long()
            dst = edge_index[1].long()
            edge_mask = (node_imp[src] + node_imp[dst]).detach().cpu().numpy()

    # benchmark inference on test set
    test_loader = loaders['test']
    mean_time, std_time = benchmark_model(model, test_loader, runs=50)

    params = count_params(model)
    ckpt_size = os.path.getsize(ckpt_path) if os.path.exists(ckpt_path) else None

    print('Explainability results for sample index', index)
    print('node_mask shape:', node_mask.shape)
    topk_nodes = np.argsort(-node_mask)[:10]
    print('Top nodes:', topk_nodes.tolist())
    print('Top edge mask values (first 20):', edge_mask[:20].tolist())
    print('Model params:', params)
    if ckpt_size is not None:
        print('Checkpoint size (bytes):', ckpt_size)
    print('Inference time per sample (s): mean %.6f std %.6f' % (mean_time, std_time))


if __name__ == '__main__':
    # default: explain attention model saved earlier
    explain_sample('best_model_attention_50.pt', index=0)
