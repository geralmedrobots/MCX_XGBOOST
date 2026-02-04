from pathlib import Path
import numpy as np
from joblib import load
import xgboost as xgb
from extract_features import extract_features
import time

MODEL_JOBLIB = Path("dummy_xgboost/model/xgb_skin.joblib")


def load_images(input_path: Path) -> np.ndarray:
    """Load images array expected shape (N, 6, H, W). Accepts .npy file.

    If a single measurement arrives as (6, H, W), we add the batch axis to make
    (N=1, 6, H, W).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if input_path.suffix.lower() != ".npy":
        raise ValueError("Only .npy inputs are supported")
    arr = np.load(input_path)
    if arr.ndim == 3 and arr.shape[0] == 6:
        # (6, H, W) -> (1, 6, H, W)
        arr = arr[np.newaxis, ...]
    elif arr.ndim == 4 and arr.shape[1] == 6:
        pass
    else:
        raise ValueError(f"Expected shape (6,H,W) or (N,6,H,W), got {arr.shape}")
    return arr.astype(np.float32)


def predict_sto2_chb(images: np.ndarray, model_path: Path = MODEL_JOBLIB) -> np.ndarray:
    """Return predictions (N, 2) = [sto2, chb]."""
    model: xgb.XGBRegressor = load(model_path)
    X = np.stack([extract_features(img) for img in images], axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    preds = model.predict(X)
    return preds


def main():
    files = list(Path("dummy_xgboost/xgboost_training_dataset").glob("*.npy"))
    images = [load_images(f) for f in files]

    pred = []
    start = time.time()
    for i, img in enumerate(images):
        if i == 2000:
            at_fifty = time.time()
        pred.append(predict_sto2_chb(img)[0])

    end = time.time()
    print(f"Processed {len(files)} images in {end - start:.2f} seconds.")
    print(f"Processed the last {len(files) - 2000} images in {end - at_fifty:.2f} seconds.")  # type: ignore
    print(f"FPS: {(len(files) - 2000) / (end - at_fifty):.2f} images/second")  # type: ignore


if __name__ == "__main__":
    main()
