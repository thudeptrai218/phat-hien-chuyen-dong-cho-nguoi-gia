from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np


POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24),
    (23, 24), (23, 25), (24, 26), (25, 27),
    (26, 28), (27, 29), (28, 30), (29, 31),
    (30, 32), (27, 31), (28, 32),
)

TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
TASK_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task"


def ensure_task_model(model_path=TASK_MODEL_PATH):
    model_path = Path(model_path)
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(TASK_MODEL_URL, model_path)
    return model_path


class PoseBackend:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        self.mode = "solutions" if hasattr(mp, "solutions") else "tasks"
        if self.mode == "solutions":
            self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
            self.drawer = mp.solutions.drawing_utils
            self.connections = mp.solutions.pose.POSE_CONNECTIONS
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_task_model())),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
            )
            self.pose = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.mode == "solutions":
            result = self.pose.process(rgb)
            return result.pose_landmarks.landmark if result.pose_landmarks else []

        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.pose.detect(image)
        return result.pose_landmarks[0] if result.pose_landmarks else []

    def draw(self, frame_bgr, landmarks):
        if not landmarks:
            return

        height, width = frame_bgr.shape[:2]
        points = []
        for lm in landmarks:
            x = int(max(0, min(1, lm.x)) * width)
            y = int(max(0, min(1, lm.y)) * height)
            points.append((x, y))

        for start, end in POSE_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(frame_bgr, points[start], points[end], (50, 130, 220), 2, cv2.LINE_AA)

        for point in points:
            cv2.circle(frame_bgr, point, 3, (20, 190, 120), -1, cv2.LINE_AA)

    def close(self):
        self.pose.close()


def flatten_landmarks(landmarks):
    if not landmarks:
        return [0.0] * (33 * 4)

    values = []
    for lm in landmarks:
        visibility = getattr(lm, "visibility", 0.0)
        values.extend([lm.x, lm.y, lm.z, visibility])

    missing = 33 - len(landmarks)
    if missing > 0:
        values.extend([0.0] * missing * 4)

    return values[: 33 * 4]
