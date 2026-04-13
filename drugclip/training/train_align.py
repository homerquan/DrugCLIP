import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
import pandas as pd

from drugclip.utils.chemistry import smiles_to_schnet_data
from drugclip.models.align_model import DrugCLIP


class GraphTextDataset(Dataset):
    def __init__(self, data_list):
        # Filter out items where RDKit failed to generate 3D coords
        self.data_list = [d for d in data_list if d[0] is not None]

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # Returns (PyG Data, Text description)
        return self.data_list[idx][0], self.data_list[idx][1]


def collate_fn(batch):
    graphs, texts = zip(*batch)
    batched_graph = Batch.from_data_list(graphs)
    return batched_graph, list(texts)


def get_synthetic_data(num_samples=250):
    print(
        f"Generating synthetic drug-text pairs for pretraining (using {num_samples} samples)..."
    )
    # For demonstration without dependency build issues, we use a sample list
    sample_smiles = [
        (
            "CC(=O)OC1=CC=CC=C1C(=O)O",
            "A common NSAID with anti-inflammatory properties, generally safe at standard doses.",
        ),
        (
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "A central nervous system stimulant, often found in coffee and tea.",
        ),
        (
            "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
            "A steroid hormone related to muscle growth and reproductive functions.",
        ),
        (
            "C1=CC=C(C=C1)C(C2=CC=CC=C2)(C3=CC=CC=C3)N4C=CN=C4",
            "An antifungal medication used to treat various infections.",
        ),
        (
            "CC(C)(C)NCC(O)C1=CC(=O)NC2=C1C=CC=C2",
            "A beta-2 adrenergic receptor agonist used for asthma.",
        ),
        (
            "CN1CCC(C(C1)O)C2=CC=CC=C2",
            "A compound with potential neurological activity.",
        ),
        (
            "C1=CC=C(C=C1)S(=O)(=O)N",
            "A sulfonamide derivative with antibacterial properties.",
        ),
        (
            "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
            "A tyrosine kinase inhibitor used in cancer treatment.",
        ),
    ]
    # Replicate to get enough batches
    sample_smiles = (sample_smiles * (num_samples // len(sample_smiles) + 1))[
        :num_samples
    ]

    dataset_items = []
    print("Generating 3D conformations...")
    for smiles, text in sample_smiles:
        graph_data = smiles_to_schnet_data(smiles)
        if graph_data is not None:
            dataset_items.append((graph_data, text))

    print(f"Successfully processed {len(dataset_items)} synthetic molecules.")
    return dataset_items


def get_real_data(csv_path="data/moltextnet/train.csv", max_samples=10000):
    print(f"Loading real dataset from {csv_path}...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Please run download command first."
        )

    df = pd.read_csv(csv_path)
    if max_samples:
        df = df.head(max_samples)

    dataset_items = []
    print(f"Generating 3D conformations for {len(df)} real molecules...")
    for _, row in df.iterrows():
        smiles = row["smiles"]
        text = str(row["text"])
        graph_data = smiles_to_schnet_data(smiles)
        if graph_data is not None:
            dataset_items.append((graph_data, text))

    print(f"Successfully processed {len(dataset_items)} real molecules.")
    return dataset_items


def train(quick_validate=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 50)
    print(f"TRAINING DEVICE: {device}")
    if torch.cuda.is_available():
        print(f"GPU MODEL: {torch.cuda.get_device_name(0)}")
    print("=" * 50)

    # 1. Load data
    if quick_validate:
        dataset_items = get_synthetic_data(num_samples=250)
        num_epochs = 2
    else:
        csv_path = "data/moltextnet/train.csv"
        dataset_items = get_real_data(csv_path, max_samples=2000)
        num_epochs = 10

    dataset = GraphTextDataset(dataset_items)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

    # 2. Init model
    model = DrugCLIP(
        hidden_channels=64, out_dim=128, text_model="distilbert-base-uncased"
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # 3. Train loop
    print("Starting Training...")
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_idx, (graph_batch, text_list) in enumerate(dataloader):
            graph_batch = graph_batch.to(device)
            optimizer.zero_grad()

            logits_per_graph, logits_per_text = model(
                graph_batch.z, graph_batch.pos, graph_batch.batch, text_list
            )

            # Ground truth is identity matrix (graphs and texts match diagonally)
            labels = torch.arange(len(text_list), device=device)
            loss_g = F.cross_entropy(logits_per_graph, labels)
            loss_t = F.cross_entropy(logits_per_text, labels)
            loss = (loss_g + loss_t) / 2

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{num_epochs} - Loss: {total_loss / len(dataloader):.4f}"
        )

    # 4. Save model
    os.makedirs("runs/align", exist_ok=True)
    torch.save(model.state_dict(), "runs/align/best.ckpt")
    print("Training complete! Model saved to runs/align/best.ckpt")


if __name__ == "__main__":
    train()
