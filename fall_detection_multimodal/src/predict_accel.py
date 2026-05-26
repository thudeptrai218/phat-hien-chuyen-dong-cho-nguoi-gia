import argparse

import pandas as pd
import torch

from config import AccelConfig
from dataset import make_accel_windows
from fusion import late_fusion
from models import AccelCNN
from train_utils import get_device


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    cfg = AccelConfig()
    df = pd.read_csv(args.csv)
    x, _ = make_accel_windows(df, cfg.window_size, cfg.stride_size)

    device = get_device()
    checkpoint = torch.load(args.model, map_location=device)
    model = AccelCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    scores = []
    for window in x:
        tensor = torch.tensor(window[None, ...], dtype=torch.float32, device=device)
        prob = torch.softmax(model(tensor), dim=1)[0, 1].item()
        scores.append(prob)

    mean_score = sum(scores) / len(scores)
    label, final_score = late_fusion(mean_score, None, threshold=args.threshold)
    label_vi = "té ngã" if label == "fall" else "không té ngã"
    print(f"Điểm té ngã từ gia tốc={final_score:.4f} dự đoán={label_vi}")


if __name__ == "__main__":
    main()
