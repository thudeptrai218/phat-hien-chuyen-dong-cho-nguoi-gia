import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import PoseConfig
from dataset import ArrayDataset, make_pose_sequences
from models import PoseLSTM
from train_utils import get_device, stratified_split, train_classifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True, help="One or more pose CSV files.")
    parser.add_argument("--model-out", default="models/pose_lstm.pt")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = PoseConfig()
    df = pd.concat([pd.read_csv(path) for path in args.csv], ignore_index=True)
    x, y = make_pose_sequences(df, cfg.sequence_len, cfg.stride)
    x_train, x_val, y_train, y_val = stratified_split(x, y, test_size=0.2)

    train_loader = DataLoader(ArrayDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(ArrayDataset(x_val, y_val), batch_size=cfg.batch_size)

    model = PoseLSTM(input_dim=x.shape[-1])
    device = get_device()
    model = train_classifier(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs or cfg.epochs,
        lr=cfg.learning_rate,
        device=device,
    )

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": cfg.__dict__, "input_dim": x.shape[-1]}, out)
    print(f"Đã lưu model vào: {out}")


if __name__ == "__main__":
    main()
