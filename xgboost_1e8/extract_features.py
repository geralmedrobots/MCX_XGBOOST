import numpy as np


def extract_features(img6hw: np.ndarray) -> np.ndarray:
    """
    img6hw: numpy array with shape (6, H, W) representing 6 wavelengths.
    Returns: feature vector shape (F,)
    """
    assert (
        img6hw.ndim == 3 and img6hw.shape[0] == 6
    ), f"Expected (6,H,W), got {img6hw.shape}"

    x = img6hw.astype(np.float32)
    # Guard against NaN/Inf coming from simulation logs
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    feats = []
    # Per-channel summary statistics
    for c in range(6):
        v = x[c].ravel()
        feats.extend(
            [
                v.mean(),
                v.std(),
                v.min(),
                v.max(),
                np.percentile(v, 10),
                np.percentile(v, 50),
                np.percentile(v, 90),
            ]
        )

    # Cross-channel global means (ratios are typically informative)
    ch_means = [x[c].mean() for c in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            # ratio and difference of means
            feats.append(ch_means[i] / (ch_means[j] + 1e-12))
            feats.append(ch_means[i] - ch_means[j])

    feats_arr = np.array(feats, dtype=np.float32)
    # Replace any residual NaN/Inf and clip extreme ratios
    feats_arr = np.nan_to_num(feats_arr, nan=0.0, posinf=1e6, neginf=-1e6)
    feats_arr = np.clip(feats_arr, -1e6, 1e6)
    return feats_arr
