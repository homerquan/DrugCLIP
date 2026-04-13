import argparse
import sys
import os


def main():
    parser = argparse.ArgumentParser(
        description="drugclip - Multimodal Graph-Text Drug Design CLI"
    )
    subparsers = parser.add_subparsers(dest="command")

    # Data commands
    data_parser = subparsers.add_parser("data")
    data_subparsers = data_parser.add_subparsers(dest="data_command")

    download_parser = data_subparsers.add_parser("download")
    download_parser.add_argument(
        "dataset",
        type=str,
        choices=["pubchemstm", "moltextnet", "tdc-tox", "chembl", "all"],
    )
    download_parser.add_argument(
        "--max-samples", type=int, default=None, help="Limit number of samples"
    )

    # Train commands
    train_parser = subparsers.add_parser("train")
    train_subparsers = train_parser.add_subparsers(dest="train_command")

    align_parser = train_subparsers.add_parser("align")
    align_parser.add_argument(
        "--config", type=str, default="configs/align_pubchemstm.yaml"
    )
    align_parser.add_argument(
        "--quick-validate",
        action="store_true",
        help="Run a quick 2-epoch training on synthetic data to validate the pipeline",
    )

    # Infer commands
    infer_parser = subparsers.add_parser("infer")
    infer_parser.add_argument("--goal-text", type=str, required=True)
    infer_parser.add_argument("--reference-smiles", type=str)
    infer_parser.add_argument("--top-n", type=int, default=20)
    infer_parser.add_argument("--checkpoint", type=str, default="runs/align/best.ckpt")

    args = parser.parse_args()

    if args.command == "data" and args.data_command == "download":
        sys.path.insert(
            0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        )
        from drugclip.data.download import (
            download_moltextnet,
            download_tdc_tox,
            download_chembl,
        )

        # Pass dummy arguments based on what was typed
        dataset = args.dataset
        if dataset in ["moltextnet", "pubchemstm", "all"]:
            download_moltextnet(max_samples=getattr(args, "max_samples", None))
        if dataset in ["tdc-tox", "all"]:
            download_tdc_tox()
        if dataset in ["chembl", "all"]:
            download_chembl()

    if args.command == "train" and args.train_command == "align":
        print(f"Starting alignment training using config: {args.config}")
        if args.quick_validate:
            print("Quick validate mode enabled.")
        # Run the training script we just built
        sys.path.insert(
            0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        )
        from drugclip.training.train_align import train

        train(quick_validate=args.quick_validate)

    elif args.command == "infer":
        print(f"Loading checkpoint: {args.checkpoint}")
        print(f"Goal: {args.goal_text}")
        print(f"Reference: {args.reference_smiles}")
        print(f"Returning top {args.top_n} candidates...")
        # Inference logic would go here

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
