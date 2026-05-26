import argparse
from collections import deque

import cv2

from config import PoseConfig
from fusion import late_fusion
from pose_backend import PoseBackend, flatten_landmarks
from train_utils import get_device
from video_inference import draw_text, load_pose_model, predict_pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Đường dẫn tới tệp video đầu vào")
    parser.add_argument("--pose-model", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Không thể mở video: {args.video}")

    cfg = PoseConfig()
    device = get_device()
    model = load_pose_model(args.pose_model, cfg, device)

    seq = deque(maxlen=cfg.sequence_len)
    fps = cap.get(cv2.CAP_PROP_FPS)
    wait_ms = max(1, int(1000 / fps)) if fps and fps > 0 else 1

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

            label, score = late_fusion(None, pose_score, threshold=args.threshold)
            color = (0, 0, 255) if label == "fall" else (0, 180, 0)
            text = (
                f"{'TÉ NGÃ' if label == 'fall' else 'BÌNH THƯỜNG'} | điểm={score:.2f}"
                if pose_score is not None
                else "Chưa load model pose"
            )
            cv2.rectangle(frame, (12, 12), (min(frame.shape[1] - 12, 620), 64), (0, 0, 0), -1)
            draw_text(frame, text, (20, 26), color, font_size=26)

            pose.draw(frame, landmarks)

            cv2.imshow("Fall detection demo", frame)
            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break
    finally:
        pose.close()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
