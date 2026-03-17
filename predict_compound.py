"""
Predict toxicity of a compound from its SMILES string.
Draws the molecular structure and prints per-task toxicity probabilities.

Usage:
    python predict_compound.py --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1"
    python predict_compound.py --smiles "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
"""
import argparse
import os
import numpy as np
import torch
from torch_geometric.utils import from_smiles
from torch_geometric.data import Batch
from model import GINEModel

TOX21_TASKS = [
    'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase',
    'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE',
    'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53',
]


def smiles_to_graph(smiles):
    """Convert SMILES to a PyG Data object using the same featurization as Tox21."""
    data = from_smiles(smiles)
    if data is None or data.x is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    return data


def draw_molecule(smiles, out_path='molecule.png'):
    """Draw the 2D molecular structure and save as PNG."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"WARNING: RDKit could not parse SMILES: {smiles}")
            return None
        img = Draw.MolToImage(mol, size=(400, 400))
        img.save(out_path)
        return out_path
    except ImportError:
        print("WARNING: RDKit not installed — skipping molecule drawing.")
        return None


def predict(smiles, ckpt_path, device='cpu', use_attention=True):
    """Run toxicity prediction on a SMILES string."""
    device = torch.device(device)
    data = smiles_to_graph(smiles)

    in_channels = data.x.shape[1]
    num_tasks = len(TOX21_TASKS)
    edge_dim = data.edge_attr.shape[1] if data.edge_attr is not None else None

    model = GINEModel(
        in_channels, hidden_dim=128, num_layers=3,
        num_tasks=num_tasks, edge_dim=edge_dim,
        use_attention=use_attention,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    batch = Batch.from_data_list([data]).to(device)
    with torch.no_grad():
        logits = model(
            batch.x, batch.edge_index,
            getattr(batch, 'edge_attr', None),
            batch.batch
        )
    logits = logits.squeeze(0).cpu().numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    return probs


def compute_node_attributions(smiles, ckpt_path, device='cpu', use_attention=True, target_task=0):
    """Compute gradient-based node importance for a given task."""
    device = torch.device(device)
    data = smiles_to_graph(smiles)

    in_channels = data.x.shape[1]
    num_tasks = len(TOX21_TASKS)
    edge_dim = data.edge_attr.shape[1] if data.edge_attr is not None else None

    model = GINEModel(
        in_channels, hidden_dim=128, num_layers=3,
        num_tasks=num_tasks, edge_dim=edge_dim,
        use_attention=use_attention,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    x = data.x.float().to(device).clone().detach().requires_grad_(True)
    edge_index = data.edge_index.to(device)
    ea = data.edge_attr.float().to(device) if data.edge_attr is not None else None
    batch_idx = torch.zeros(x.shape[0], dtype=torch.long, device=device)

    out = model(x, edge_index, ea, batch_idx)
    score = out[0, target_task]
    model.zero_grad()
    score.backward()
    node_imp = x.grad.abs().sum(dim=1).detach().cpu().numpy() if x.grad is not None else np.zeros(x.shape[0])
    return node_imp


def draw_molecule_with_attributions(smiles, node_imp, out_path='molecule_attr.png'):
    """Draw molecule with atom coloring based on node importance."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
        from rdkit.Chem.Draw import rdMolDraw2D
        import matplotlib.cm as cm
        from PIL import Image
        import io

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"WARNING: RDKit could not parse SMILES: {smiles}")
            return None

        # normalize importance to [0, 1]
        if node_imp.max() > 0:
            norm_imp = node_imp / node_imp.max()
        else:
            norm_imp = node_imp

        # create atom highlight colors using a colormap (Reds)
        cmap = cm.get_cmap('Reds')
        atom_colors = {}
        atom_radii = {}
        highlight_atoms = list(range(mol.GetNumAtoms()))
        for idx in range(min(len(norm_imp), mol.GetNumAtoms())):
            rgba = cmap(float(norm_imp[idx]))
            atom_colors[idx] = (rgba[0], rgba[1], rgba[2], 0.6)
            atom_radii[idx] = 0.4

        drawer = rdMolDraw2D.MolDraw2DSVG(500, 500)
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer, mol,
            highlightAtoms=highlight_atoms,
            highlightAtomColors=atom_colors,
            highlightAtomRadii=atom_radii,
        )
        drawer.FinishDrawing()
        svg_text = drawer.GetDrawingText()

        # save SVG
        svg_path = out_path.replace('.png', '.svg')
        with open(svg_path, 'w') as f:
            f.write(svg_text)

        # also try saving PNG via cairosvg or pillow fallback
        try:
            import cairosvg
            cairosvg.svg2png(bytestring=svg_text.encode(), write_to=out_path)
        except ImportError:
            # fallback: save basic PNG without attribution overlay
            img = Draw.MolToImage(mol, size=(500, 500))
            img.save(out_path)
            print(f"  (cairosvg not installed — attribution overlay saved as SVG only: {svg_path})")

        return svg_path
    except ImportError as e:
        print(f"WARNING: Missing library for attribution drawing: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='Predict drug toxicity from SMILES')
    parser.add_argument('--smiles', type=str, required=True, help='SMILES string of the compound')
    parser.add_argument('--ckpt', type=str, default='best_model_attention_50.pt', help='Model checkpoint')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--use-attention', action='store_true', default=True)
    parser.add_argument('--no-attention', dest='use_attention', action='store_false')
    parser.add_argument('--threshold', type=float, default=0.5, help='Probability threshold for toxic/non-toxic')
    parser.add_argument('--out-dir', type=str, default='predictions', help='Output directory for images')
    parser.add_argument('--explain-task', type=int, default=None, help='Task index (0-11) for gradient attribution visualization')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    smiles = args.smiles

    print(f"\n{'='*60}")
    print(f"  Drug Toxicity Prediction (Tox21)")
    print(f"{'='*60}")
    print(f"\n  SMILES: {smiles}")

    # draw molecular structure
    mol_path = os.path.join(args.out_dir, 'molecule.png')
    drawn = draw_molecule(smiles, mol_path)
    if drawn:
        print(f"  Structure saved: {mol_path}")

    # predict
    probs = predict(smiles, args.ckpt, args.device, args.use_attention)

    print(f"\n  {'Task':<20} {'Probability':>12} {'Prediction':>12}")
    print(f"  {'-'*20} {'-'*12} {'-'*12}")
    toxic_count = 0
    for i, (task, prob) in enumerate(zip(TOX21_TASKS, probs)):
        label = 'TOXIC' if prob >= args.threshold else 'Non-toxic'
        if prob >= args.threshold:
            toxic_count += 1
        print(f"  {task:<20} {prob:>11.4f}  {label:>11}")

    print(f"\n  Summary: {toxic_count}/{len(TOX21_TASKS)} tasks predicted toxic (threshold={args.threshold})")

    # optional: gradient attribution visualization
    if args.explain_task is not None:
        task_idx = args.explain_task
        if 0 <= task_idx < len(TOX21_TASKS):
            print(f"\n  Computing attributions for task: {TOX21_TASKS[task_idx]}...")
            node_imp = compute_node_attributions(smiles, args.ckpt, args.device, args.use_attention, task_idx)
            attr_path = os.path.join(args.out_dir, 'molecule_attr.png')
            svg = draw_molecule_with_attributions(smiles, node_imp, attr_path)
            if svg:
                print(f"  Attribution map saved: {svg}")
            # print top atoms
            top_atoms = np.argsort(-node_imp)[:5]
            print(f"  Top-5 important atoms (indices): {top_atoms.tolist()}")
            print(f"  Importance scores: {[round(float(node_imp[a]), 4) for a in top_atoms]}")
        else:
            print(f"  Invalid task index: {task_idx}. Must be 0-{len(TOX21_TASKS)-1}")
    else:
        # auto-explain the highest-probability toxic task
        max_task = int(np.argmax(probs))
        print(f"\n  Auto-explaining highest-risk task: {TOX21_TASKS[max_task]} (prob={probs[max_task]:.4f})")
        node_imp = compute_node_attributions(smiles, args.ckpt, args.device, args.use_attention, max_task)
        attr_path = os.path.join(args.out_dir, 'molecule_attr.png')
        svg = draw_molecule_with_attributions(smiles, node_imp, attr_path)
        if svg:
            print(f"  Attribution map saved: {svg}")
        top_atoms = np.argsort(-node_imp)[:5]
        print(f"  Top-5 important atoms (indices): {top_atoms.tolist()}")
        print(f"  Importance scores: {[round(float(node_imp[a]), 4) for a in top_atoms]}")

    print(f"\n{'='*60}\n")


if __name__ == '__main__':
    main()
