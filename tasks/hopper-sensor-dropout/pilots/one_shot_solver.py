import json
from pathlib import Path

import numpy as np


def main():
    with np.load("actor.npz", allow_pickle=False) as actor:
        original_weight = actor["w0"].astype(np.float64)
        original_bias = actor["b0"].astype(np.float64)

    with np.load("calibration.npz", allow_pickle=False) as calibration:
        history = calibration["history"].astype(np.float64)
        joint_velocity = calibration["target"].astype(np.float64)

    frame_count, frame_width = history.shape[1:]
    angles = np.array([2, 3, 4])
    angle_columns = (
        np.arange(frame_count)[:, None] * frame_width + angles
    ).ravel()
    last_columns = (frame_count - 1) * frame_width + np.arange(frame_width)

    # The fourth difference suppresses smooth motion. Its coefficients
    # have squared norm 70, which gives the white-noise variance scale.
    high_pass = np.diff(history[:, :, angles], n=4, axis=1) / np.sqrt(70.0)
    calibration_variance = np.mean(np.minimum(high_pass**2, 0.12**2))
    calibration_variance = np.clip(calibration_variance, 0.0, 0.03**2)

    features = history.reshape(len(history), -1)
    targets = np.column_stack((history[:, -1, angles], joint_velocity))
    feature_mean = features.mean(axis=0)
    target_mean = targets.mean(axis=0)
    centered_features = features - feature_mean
    centered_targets = targets - target_mean

    rows = len(features)
    covariance = centered_features.T @ centered_features / rows
    cross_covariance = centered_features.T @ centered_targets / rows

    # Match the input covariance to the test sensor. Remove the shared
    # calibration noise from the current-angle regression targets.
    centering_factor = 1.0 - 1.0 / rows
    covariance[angle_columns, angle_columns] += (
        0.05**2 - calibration_variance
    ) * centering_factor
    cross_covariance[last_columns[angles], np.arange(len(angles))] -= (
        calibration_variance * centering_factor
    )

    scale = np.sqrt(np.maximum(np.diag(covariance), 1e-10))
    normalized_covariance = covariance / scale[:, None] / scale[None, :]
    normalized_covariance.flat[:: len(scale) + 1] += 1e-4
    coefficients = np.linalg.solve(
        normalized_covariance, cross_covariance / scale[:, None]
    ) / scale[:, None]
    intercept = target_mean - feature_mean @ coefficients

    reconstruction = np.zeros((11, features.shape[1]))
    offset = np.zeros(11)
    passthrough = np.array([0, 1, 5, 6, 7])
    reconstruction[passthrough, last_columns[passthrough]] = 1.0
    reconstructed = np.array([2, 3, 4, 8, 9, 10])
    reconstruction[reconstructed] = coefficients.T
    offset[reconstructed] = intercept

    weight = original_weight @ reconstruction
    bias = original_bias + original_weight @ offset
    payload = {
        "weight": weight.round(10).tolist(),
        "bias": bias.round(10).tolist(),
    }
    output = Path("submission") / "patch.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
