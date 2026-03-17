import torch
from torch_geometric.datasets import MoleculeNet
from torch_geometric.data import DataLoader

def load_tox21(root: str = 'data', batch_size: int = 32, splits=(0.8, 0.1, 0.1), seed: int = 42):
    dataset = MoleculeNet(root, 'Tox21')
    num = len(dataset)
    train_len = int(num * splits[0])
    val_len = int(num * splits[1])
    test_len = num - train_len - val_len
    torch.manual_seed(seed)
    train, val, test = torch.utils.data.random_split(dataset, [train_len, val_len, test_len])
    loaders = {
        'train': DataLoader(train, batch_size=batch_size, shuffle=True),
        'val': DataLoader(val, batch_size=batch_size, shuffle=False),
        'test': DataLoader(test, batch_size=batch_size, shuffle=False),
        'dataset': dataset,
    }
    return loaders

if __name__ == '__main__':
    loaders = load_tox21()
    for batch in loaders['train']:
        print(batch)
        break
