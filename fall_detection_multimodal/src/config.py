from dataclasses import dataclass


@dataclass(frozen=True)
class AccelConfig:
    sample_rate_hz: int = 50
    window_seconds: float = 2.0
    stride_seconds: float = 0.5
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-3

    @property
    def window_size(self) -> int:
        return int(self.sample_rate_hz * self.window_seconds)

    @property
    def stride_size(self) -> int:
        return int(self.sample_rate_hz * self.stride_seconds)


@dataclass(frozen=True)
class PoseConfig:
    sequence_len: int = 32
    stride: int = 8
    batch_size: int = 16
    epochs: int = 20
    learning_rate: float = 1e-3
    num_landmarks: int = 33
    values_per_landmark: int = 4

    @property
    def feature_dim(self) -> int:
        return self.num_landmarks * self.values_per_landmark

