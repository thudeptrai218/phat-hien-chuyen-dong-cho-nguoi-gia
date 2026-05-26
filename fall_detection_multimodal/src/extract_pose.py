import argparse
from pathlib import Path

import cv2
import pandas as pd

from pose_backend import PoseBackend, flatten_landmarks


def landmark_columns():
    cols = []
    for idx in range(33):
        cols.extend([f"lm{idx}_x", f"lm{idx}_y", f"lm{idx}_z", f"lm{idx}_visibility"])
    return cols


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", type=int, required=True, choices=[0, 1])
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Không thể mở video: {args.video}")

    rows = []
    pose = PoseBackend()
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            landmarks = pose.detect(frame)
            values = flatten_landmarks(landmarks)
            rows.append([frame_idx, args.label, *values])
            frame_idx += 1
    finally:
        pose.close()

    cap.release()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["frame", "label", *landmark_columns()]).to_csv(out, index=False)
    print(f"Đã ghi file: {out}")


if __name__ == "__main__":
    main()
