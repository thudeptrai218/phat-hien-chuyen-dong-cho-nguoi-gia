def late_fusion(
    accel_fall_score: float | None,
    pose_fall_score: float | None,
    accel_weight: float = 0.6,
    threshold: float = 0.5,
) -> tuple[str, float]:
    if accel_fall_score is None and pose_fall_score is None:
        return "unknown", 0.0
    if accel_fall_score is None:
        score = float(pose_fall_score)
    elif pose_fall_score is None:
        score = float(accel_fall_score)
    else:
        score = accel_weight * float(accel_fall_score) + (1.0 - accel_weight) * float(pose_fall_score)

    return ("fall" if score >= threshold else "non_fall"), score

