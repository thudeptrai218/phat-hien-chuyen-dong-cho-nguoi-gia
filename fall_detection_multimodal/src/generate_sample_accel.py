import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simulate_sequence(seconds: int, sample_rate: int, fall: bool, rng: np.random.Generator):
    n = seconds * sample_rate
    t = np.arange(n) / sample_rate
    x = rng.normal(0.0, 0.08, n)
    y = rng.normal(0.0, 0.08, n)
    z = 1.0 + rng.normal(0.0, 0.08, n)
    label = np.zeros(n, dtype=int)

    if fall:
        center = rng.integers(sample_rate, n - sample_rate)
        impact_width = max(3, sample_rate // 10)
        drop_width = max(8, sample_rate // 4)
        x[center - drop_width:center] += np.linspace(0.0, 1.2, drop_width)
        y[center - drop_width:center] += np.linspace(0.0, -1.0, drop_width)
        z[center - drop_width:center] += np.linspace(0.0, -0.8, drop_width)
        z[center:center + impact_width] += rng.normal(3.0, 0.4, impact_width)
        x[center:center + impact_width] += rng.normal(1.5, 0.3, impact_width)
        y[center:center + impact_width] += rng.normal(-1.2, 0.3, impact_width)
        z[center + impact_width:] = 0.2 + rng.normal(0.0, 0.05, n - center - impact_width)
        label[center - sample_rate // 2:center + sample_rate] = 1
    else:
        activity = rng.choice(["walk", "sit", "stand"])
        if activity == "walk":
            x += 0.25 * np.sin(2 * np.pi * 1.8 * t)
            y += 0.15 * np.cos(2 * np.pi * 1.8 * t)
            z += 0.12 * np.sin(2 * np.pi * 3.6 * t)
        elif activity == "sit":
            transition = n // 2
            z[transition:] -= 0.15
            x[transition - 10:transition + 10] += np.linspace(0.0, 0.35, 20)

    return pd.DataFrame({"timestamp": t, "x": x, "y": y, "z": z, "label": label})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/sample_accel.csv")
    parser.add_argument("--sequences", type=int, default=80)
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = []
    for i in range(args.sequences):
        fall = i % 2 == 0
        df = simulate_sequence(args.seconds, args.sample_rate, fall, rng)
        df["sequence_id"] = i
        frames.append(df)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    print(f"Đã ghi file: {out}")


if __name__ == "__main__":
    main()
