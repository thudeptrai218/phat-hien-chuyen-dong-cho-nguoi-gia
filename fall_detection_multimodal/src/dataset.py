import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


ACCEL_COLUMNS = ["x", "y", "z", "magnitude"]


def add_magnitude(df: pd.DataFrame) -> pd.DataFrame:
    required = {"x", "y", "z"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing accelerometer columns: {sorted(missing)}")

    out = df.copy()
    out["magnitude"] = np.sqrt(out["x"] ** 2 + out["y"] ** 2 + out["z"] ** 2)
    return out


def standardize_windows(windows: np.ndarray) -> np.ndarray:
    mean = windows.mean(axis=(0, 2), keepdims=True)
    std = windows.std(axis=(0, 2), keepdims=True)
    return (windows - mean) / (std + 1e-6)


def make_accel_windows(
    df: pd.DataFrame,
    window_size: int,
    stride_size: int,
    label_col: str = "label",
) -> tuple[np.ndarray, np.ndarray]:
    df = add_magnitude(df)
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    values = df[ACCEL_COLUMNS].to_numpy(dtype=np.float32)
    labels = df[label_col].to_numpy(dtype=np.int64)

    xs = []
    ys = []
    for start in range(0, len(df) - window_size + 1, stride_size):
        end = start + window_size
        window = values[start:end]
        label = int(np.round(labels[start:end].mean()))
        xs.append(window.T)
        ys.append(label)

    if not xs:
        raise ValueError("Not enough rows to create one accelerometer window.")

    x = np.stack(xs).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    return standardize_windows(x), y


def make_pose_sequences(
    df: pd.DataFrame,
    sequence_len: int,
    stride: int,
    label_col: str = "label",
) -> tuple[np.ndarray, np.ndarray]:
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    feature_cols = [c for c in df.columns if c not in {"frame", "timestamp", label_col}]
    if not feature_cols:
        raise ValueError("No pose feature columns found.")

    values = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    labels = df[label_col].to_numpy(dtype=np.int64)

    xs = []
    ys = []
    for start in range(0, len(df) - sequence_len + 1, stride):
        end = start + sequence_len
        xs.append(values[start:end])
        ys.append(int(np.round(labels[start:end].mean())))

    if not xs:
        raise ValueError("Not enough rows to create one pose sequence.")

    x = np.stack(xs).astype(np.float32)
    mean = x.mean(axis=(0, 1), keepdims=True)
    std = x.std(axis=(0, 1), keepdims=True)
    x = (x - mean) / (std + 1e-6)
    y = np.asarray(ys, dtype=np.int64)
    return x, y


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]

