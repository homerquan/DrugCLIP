import os
import argparse
import pandas as pd


def download_moltextnet(output_dir="data/moltextnet", max_samples=None):
    os.makedirs(output_dir, exist_ok=True)
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets library: pip install datasets")
        return

    print("Downloading MolTextNet (PubChemSTM alternative) from HuggingFace...")
    ds = load_dataset("liuganghuggingface/moltextnet", split="train", streaming=True)

    data = []
    for i, item in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        data.append({"smiles": item["canonical_smiles"], "text": item["description"]})
        if i % 10000 == 0 and i > 0:
            print(f"Downloaded {i} samples...")

    df = pd.DataFrame(data)
    out_path = os.path.join(output_dir, "train.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} samples to {out_path}")


def download_tdc_tox(output_dir="data/tdc_tox"):
    os.makedirs(output_dir, exist_ok=True)
    try:
        from tdc.single_pred import Tox
    except ImportError:
        print("Please install PyTDC: pip install PyTDC")
        return

    print("Downloading TDC Tox21 and ClinTox datasets...")

    tox21 = Tox(name="Tox21")
    df_tox21 = tox21.get_data()
    out_path_tox21 = os.path.join(output_dir, "tox21.csv")
    df_tox21.to_csv(out_path_tox21, index=False)
    print(f"Saved Tox21 ({len(df_tox21)} samples) to {out_path_tox21}")

    clintox = Tox(name="ClinTox")
    df_clintox = clintox.get_data()
    out_path_clintox = os.path.join(output_dir, "clintox.csv")
    df_clintox.to_csv(out_path_clintox, index=False)
    print(f"Saved ClinTox ({len(df_clintox)} samples) to {out_path_clintox}")


def download_chembl(output_dir="data/chembl"):
    os.makedirs(output_dir, exist_ok=True)
    try:
        from tdc.generation import MolGen
    except ImportError:
        print("Please install PyTDC: pip install PyTDC")
        return

    print("Downloading ChEMBL dataset via TDC...")
    chembl = MolGen(name="ChEMBL")
    df = chembl.get_data()
    out_path = os.path.join(output_dir, "chembl.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved ChEMBL ({len(df)} samples) to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download datasets for DrugCLIP pretraining"
    )
    parser.add_argument(
        "dataset",
        type=str,
        choices=["pubchemstm", "moltextnet", "tdc-tox", "chembl", "all"],
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples for large datasets like MolTextNet",
    )
    args = parser.parse_args()

    if args.dataset in ["moltextnet", "pubchemstm", "all"]:
        download_moltextnet(max_samples=args.max_samples)
    if args.dataset in ["tdc-tox", "all"]:
        download_tdc_tox()
    if args.dataset in ["chembl", "all"]:
        download_chembl()


if __name__ == "__main__":
    main()
