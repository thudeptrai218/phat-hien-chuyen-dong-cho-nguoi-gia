from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from config import PoseConfig
from fusion import late_fusion
from models import PoseLSTM
from pose_backend import PoseBackend, flatten_landmarks
from train_utils import get_device

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None


@torch.no_grad()
def predict_pose(model, sequence, device):
    x = np.asarray(sequence, dtype=np.float32)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
    tensor = torch.tensor(x[None, ...], dtype=torch.float32, device=device)
    return torch.softmax(model(tensor), dim=1)[0, 1].item()


def load_pose_model(model_path, cfg, device):
    if not model_path:
        return None

    model_path = Path(model_path)
    if not model_path.exists():
        return None

    checkpoint = torch.load(model_path, map_location=device)
    model = PoseLSTM(input_dim=checkpoint.get("input_dim", cfg.feature_dim)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def heuristic_pose_score(landmarks):
    if not landmarks:
        return None

    required = [0, 11, 12, 23, 24, 27, 28]
    if any(idx >= len(landmarks) for idx in required):
        return None

    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]
    left_hip = landmarks[23]
    right_hip = landmarks[24]
    left_ankle = landmarks[27]
    right_ankle = landmarks[28]

    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2.0
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2.0
    hip_x = (left_hip.x + right_hip.x) / 2.0
    hip_y = (left_hip.y + right_hip.y) / 2.0
    ankle_y = max(left_ankle.y, right_ankle.y)

    dx = abs(hip_x - shoulder_x)
    dy = abs(hip_y - shoulder_y)
    torso_horizontal = dx / (dx + dy + 1e-6)

    body_width = max(lm.x for lm in landmarks) - min(lm.x for lm in landmarks)
    body_height = max(lm.y for lm in landmarks) - min(lm.y for lm in landmarks)
    lying_shape = body_width / (body_width + body_height + 1e-6)

    head_y = landmarks[0].y
    head_near_floor = max(0.0, min(1.0, (head_y - 0.45) / 0.35))
    hip_near_ankle = max(0.0, min(1.0, 1.0 - abs(ankle_y - hip_y) / 0.28))

    score = (
        0.45 * torso_horizontal
        + 0.25 * lying_shape
        + 0.15 * head_near_floor
        + 0.15 * hip_near_ankle
    )
    return max(0.0, min(1.0, score))


def heuristic_frame_score(frame):
    b, g, r = cv2.split(frame)
    color_delta = r.astype(np.int16) - b.astype(np.int16)
    mask = ((b < 100) & (g < 150) & (r < 170) & (color_delta > 35)) | (
        (b < 80) & (g < 160) & (r > 140) & (color_delta > 80)
    )
    mask[:90, :] = False
    mask[int(frame.shape[0] * 0.9):, :] = False
    mask = mask.astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < 300:
        return None

    ys, xs = np.where(labels == largest)
    if len(xs) < 300:
        return None

    width = xs.max() - xs.min() + 1
    height = ys.max() - ys.min() + 1
    center_y = ((ys.min() + ys.max()) / 2.0) / frame.shape[0]
    horizontal_shape = width / (width + height + 1e-6)
    low_body = max(0.0, min(1.0, (center_y - 0.45) / 0.35))
    score = 0.7 * horizontal_shape + 0.3 * low_body
    return max(0.0, min(1.0, score))


def draw_text(frame, text, position, color, font_size=28):
    if Image is None:
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ]
    font = None
    for font_path in font_paths:
        if Path(font_path).exists():
            font = ImageFont.truetype(font_path, font_size)
            break
    if font is None:
        font = ImageFont.load_default()

    draw.text(position, text, font=font, fill=(color[2], color[1], color[0]))
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def process_video(
    input_path,
    output_path,
    pose_model_path=None,
    threshold=0.5,
    smoothing_window=12,
    min_consecutive=8,
):
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không thể ghi video kết quả: {output_path}")

    cfg = PoseConfig()
    device = get_device()
    model = load_pose_model(pose_model_path, cfg, device)
    seq = deque(maxlen=cfg.sequence_len)
    score_history = deque(maxlen=max(1, int(smoothing_window)))
    fall_frames = 0
    scored_frames = 0
    consecutive_fall = 0
    max_consecutive_fall = 0
    peak_score = 0.0
    last_label = "unknown"
    last_score = 0.0

    pose = PoseBackend()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            landmarks = pose.detect(frame)
            seq.append(flatten_landmarks(landmarks))

            pose_score = None
            if model is not None and len(seq) == cfg.sequence_len:
                pose_score = predict_pose(model, list(seq), device)
            elif model is None:
                pose_score = heuristic_pose_score(landmarks)
                if pose_score is None:
                    pose_score = heuristic_frame_score(frame)

            score = 0.0
            label = "unknown"
            if pose_score is not None:
                score_history.append(pose_score)
                smoothed_score = float(np.mean(score_history))
                raw_label, score = late_fusion(None, smoothed_score, threshold=threshold)
                if raw_label == "fall":
                    consecutive_fall += 1
                else:
                    consecutive_fall = 0

                max_consecutive_fall = max(max_consecutive_fall, consecutive_fall)
                peak_score = max(peak_score, score)
                label = "fall" if consecutive_fall >= min_consecutive else "non_fall"
                scored_frames += 1
                last_label = label
                last_score = score
                if label == "fall":
                    fall_frames += 1

            color = (0, 0, 255) if label == "fall" else (0, 180, 0)
            if pose_score is None:
                text = "Đang phân tích..."
            elif model is None:
                text = f"{'TÉ NGÃ' if label == 'fall' else 'BÌNH THƯỜNG'} | heuristic={score:.2f}"
            else:
                text = f"{'TÉ NGÃ' if label == 'fall' else 'BÌNH THƯỜNG'} | điểm={score:.2f}"

            cv2.rectangle(frame, (12, 12), (min(width - 12, 620), 64), (0, 0, 0), -1)
            draw_text(frame, text, (20, 26), color, font_size=26)

            pose.draw(frame, landmarks)

            writer.write(frame)
    finally:
        pose.close()

    cap.release()
    writer.release()

    fall_ratio = fall_frames / scored_frames if scored_frames else 0.0
    event_detected = max_consecutive_fall >= min_consecutive or fall_ratio >= 0.05

    return {
        "output_path": str(output_path),
        "total_frames": total_frames,
        "scored_frames": scored_frames,
        "fall_frames": fall_frames,
        "fall_ratio": fall_ratio,
        "last_label": last_label,
        "last_score": last_score,
        "peak_score": peak_score,
        "max_consecutive_fall": max_consecutive_fall,
        "event_detected": event_detected,
        "summary": "Phát hiện nguy cơ té ngã" if event_detected else "Chưa phát hiện té ngã rõ ràng",
        "model_loaded": model is not None,
        "prediction_mode": "Mô hình LSTM Pose" if model is not None else "Heuristic tư thế",
        "threshold": threshold,
        "smoothing_window": smoothing_window,
        "min_consecutive": min_consecutive,
    }
