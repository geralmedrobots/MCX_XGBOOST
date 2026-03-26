import re
from pathlib import Path
import numpy as np
from joblib import dump
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
from extract_features import extract_features

TRAINING_DATASET_DIRECTORY = Path("xgboost_skin/qe_and_shot/")
# MODEL_JOBLIB = Path("xgboost_skin/model/xgb_skin_qe.joblib")


def load_folder_dataset(folder: Path, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Load dataset from a folder of .npy files named like sto_70_c_150_blood_0.1_mel_0.2.npy.

    Each file must contain shape (60,60,6) or (6,60,60). Targets are parsed from
    filename tokens 'sto', 'c', 'blood', and 'mel', and 'p', 'w1', 'w2', 'w3', 'w4', 'w5'. Returns images (N,6,60,60) and targets (N,10).
    """

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(folder.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder}")
    
    files = np.random.choice(files, size=i, replace=False)

    images = []
    targets = []
    pattern = re.compile(
        r"s_(\d+(?:\.\d+)?)_c_(\d+(?:\.\d+)?)_b_(\d+(?:\.\d+)?)_m_(\d+(?:\.\d+)?)_p_(\d+(?:\.\d+)?)_w1_(\d+(?:\.\d+)?)_w2_(\d+(?:\.\d+)?)_w3_(\d+(?:\.\d+)?)_w4_(\d+(?:\.\d+)?)_w5_(\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )

    for f in files:
        m = pattern.search(f.name)
        if not m:
            raise ValueError(
                f"Filename must contain s_XX_c_YY_b_ZZ_m_WW_p_PP_w1_W1_w2_W2_w3_W3_w4_W4_w5_W5, got: {f.name}"
            )
        sto_val = float(m.group(1))
        c_val = float(m.group(2))
        blood_val = float(m.group(3))
        mel_val = float(m.group(4))
        p_val = float(m.group(5))
        w1_val = float(m.group(6))
        w2_val = float(m.group(7))
        w3_val = float(m.group(8))
        w4_val = float(m.group(9))
        w5_val = float(m.group(10))

        arr = np.load(f)
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D array (H,W,6) or (6,H,W) in {f.name}, got {arr.shape}"
            )

        if arr.shape[0] == 6:  # (6, H, W)
            img = arr
        elif arr.shape[-1] == 6:  # (H, W, 6)
            img = np.moveaxis(arr, -1, 0)
        else:
            raise ValueError(
                f"Cannot infer channel dimension=6 in {f.name}, shape {arr.shape}"
            )

        images.append(img.astype(np.float32))
        targets.append(
            [
                sto_val,
                c_val,
                blood_val,
                mel_val,
                p_val,
                w1_val,
                w2_val,
                w3_val,
                w4_val,
                w5_val,
            ]
        )

    images_np = np.stack(images, axis=0)
    targets_np = np.array(targets, dtype=np.float32)
    return images_np, targets_np


def train_xgb(images: np.ndarray, targets: np.ndarray):
    """
    images:  numpy array (N, 6, H, W)
    targets: numpy array (N, T)  T targets, e.g. 2 or 3
    """
    assert images.ndim == 4 and images.shape[1] == 6
    assert targets.ndim == 2 and targets.shape[0] == images.shape[0]

    # Build tabular feature matrix
    X = np.stack([extract_features(images[i]) for i in range(images.shape[0])], axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    y = np.nan_to_num(targets.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    base = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        reg_alpha=0.0,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
    )

    model = MultiOutputRegressor(base, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Metrics per target
    mse = mean_squared_error(y_test, y_pred, multioutput="raw_values")
    r2 = [r2_score(y_test[:, k], y_pred[:, k]) for k in range(y_test.shape[1])]  # type: ignore

    return model, (X_test, y_test, y_pred, mse, r2)


if __name__ == "__main__":
    model_path = Path(f"xgboost_skin/model/qe_and_shot.joblib")

    images, targets = load_folder_dataset(TRAINING_DATASET_DIRECTORY, i=len(list(TRAINING_DATASET_DIRECTORY.rglob("*.npy"))))
    model, (X_test, y_test, y_pred, mse, r2) = train_xgb(images, targets)

    print(f"Train samples: {len(images)}, feature dim: {X_test.shape[1]}")
    print("MSE per target:", mse)
    print("R2 per target:", r2)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(model, model_path)
    print(f"Joblib bundle saved to {model_path}\n\n")
