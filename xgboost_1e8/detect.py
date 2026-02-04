from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
import xgboost as xgb
from extract_features import extract_features

MODEL_JOBLIB = Path("xgboost_1e8/model/xgb_skin.joblib")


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


def parse_actual_from_filename(path: Path) -> np.ndarray:
    """Parse ground truth sto and cHb from filename like ...sto_0.7_c_150.npy."""
    stem = path.stem  # drop extension to avoid consuming trailing .npy
    pattern = re.search(r"sto_([0-9.+\-eE]+)_c_([0-9.+\-eE]+)", stem)
    if not pattern:
        raise ValueError(f"Cannot parse sto/c from filename: {path.name}")
    sto_val = float(pattern.group(1))
    c_val = float(pattern.group(2))
    return np.array([sto_val, c_val], dtype=np.float32)


def main():
    folders = (
        Path("xgboost_1e8/_1e8_xgboost_samples"),
        Path("xgboost_1e8/_1e7_xgboost_samples"),
        Path("xgboost_1e8/_1e6_xgboost_samples"),
        Path("xgboost_1e8/_1e9_xgboost_samples"),
        Path("xgboost_1e8/_lognormnoise002_xgboost_samples"),
        # Path("xgboost_1e8/_sto0.05_c150_xgboost_samples"),
        # Path("xgboost_1e8/_sto80_c1_xgboost_samples"),
        # Path("xgboost_1e8/xgboost_samples"),
    )
    errors = []
    for folder in folders:
        # folder = Path("dummy_xgboost/_1e8_xgboost_samples")
        # Sort files numerically by ground-truth StO2 parsed from filename (avoids lexicographic mis-order like 0.0101 before 0)
        files = sorted(
            folder.glob("*.npy"), key=lambda p: parse_actual_from_filename(p)[0]
        )

        reals = []
        preds = []
        fnames = []
        print(f"Evaluating {len(files)} files in {folder}...\n")
        for f in files:
            images = load_images(f)
            pred = predict_sto2_chb(images)[0]
            real = parse_actual_from_filename(f)
            err = pred - real
            reals.append(real)
            preds.append(pred)
            fnames.append(f.name)

            print(f"File: {f.name}")
            print(f"  Actual:      {real}")
            print(f"  Prediction:  {pred}")
            print(f"  Error:       {err}")
            print("")

        reals = np.stack(reals, axis=0)
        preds = np.stack(preds, axis=0)
        # Sort by ground-truth StO2 (ascending) and align predictions/file names
        sort_idx = np.argsort(reals[:, 0])
        reals = reals[sort_idx]
        preds = preds[sort_idx]
        fnames = [fnames[i] for i in sort_idx]
        residuals = preds - reals  # signed difference (same units as targets)
        abs_residuals = np.abs(residuals)
        mean_abs_error = abs_residuals.mean(axis=0)
        mean_abs_per_sample = abs_residuals.mean(axis=1)
        root_mean_square_error = np.sqrt((residuals**2).mean(axis=0))
        smape = np.mean(
            2 * np.abs(residuals) / (np.abs(reals) + np.abs(preds) + 1e-12), axis=0
        )
        errors.append([folder, mean_abs_error, root_mean_square_error, smape])

        idx_sto = abs_residuals[:, 0].argmax()
        idx_chb = abs_residuals[:, 1].argmax()
        idx_mean = mean_abs_per_sample.argmax()

        print("MAE:")
        print(mean_abs_error)
        print("")
        print("RMSE:")
        print(root_mean_square_error)
        print("")
        print("SMAPE:")
        print(smape)
        print("")
        print(
            f"Max StO2 abs error: {abs_residuals[idx_sto,0]}  file={fnames[idx_sto]}  real={reals[idx_sto,0]}  pred={preds[idx_sto,0]}"
        )
        print(
            f"Max cHb abs error:  {abs_residuals[idx_chb,1]}  file={fnames[idx_chb]}  real={reals[idx_chb,1]}  pred={preds[idx_chb,1]}"
        )
        print(
            f"Worst avg abs error: {mean_abs_per_sample[idx_mean]}  file={fnames[idx_mean]}  real={reals[idx_mean]}  pred={preds[idx_mean]}  residuals={residuals[idx_mean]}"
        )

        # # cHb MAE per real-value bin (100 to 200 in steps of 5)
        # bin_edges = np.arange(100, 200 + 5, 5)  # 100.00-200.00 inclusive, no 205 bin
        # bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        # chb_real = reals[:, 1]
        # chb_abs_err = abs_residuals[:, 1]
        # # right=True assigns value==1.0 to the last bin
        # bin_idx = np.digitize(chb_real, bin_edges, right=True) - 1
        # mae_per_bin = []
        # for b in range(len(bin_edges) - 1):
        #     mask = bin_idx == b
        #     if mask.any():
        #         mae_per_bin.append(chb_abs_err[mask].mean())
        #     else:
        #         mae_per_bin.append(0.0)

        # plt.figure(figsize=(9, 4))
        # plt.bar(bin_centers, mae_per_bin, width=5, align="center", edgecolor="black")
        # plt.title("cHb MAE by real-value bins")
        # plt.xlabel("Real cHb (bin centers, width=5)")
        # plt.ylabel("MAE (cHb)")
        # plt.xticks(bin_edges)
        # plt.tight_layout()
        # plt.show()

    if len(errors) > 1:
        print("\n\nSummary of errors across folders:")
        base_mae = errors[0][1]
        base_smape = errors[0][3]
        eps = 1e-12  # avoid division by zero when baseline is zero
        for idx, e in enumerate(errors):
            folder, mae, rmse, smape = e
            print("")
            print(f"Folder: {folder}")
            print(f"  MAE:  StO2={mae[0]:.4f}  cHb={mae[1]:.4f}")
            print(f"  RMSE: StO2={rmse[0]:.4f}  cHb={rmse[1]:.4f}")
            print(f"  SMAPE: StO2={smape[0]:.4f}  cHb={smape[1]:.4f}")
            if idx > 0:
                inc_sto2 = (mae[0]) / (base_mae[0] + eps)
                inc_chb = (mae[1]) / (base_mae[1] + eps)
                smape_inc_sto2 = smape[0] - base_smape[0]
                smape_inc_chb = smape[1] - base_smape[1]
                print(
                    f"  MAE increase vs first: StO2={inc_sto2:.2f}x  cHb={inc_chb:.2f}x"
                )
                print(
                    f"  SMAPE absolute increase vs first: StO2={smape_inc_sto2:.4f}  cHb={smape_inc_chb:.4f}"
                )
            print("")


if __name__ == "__main__":
    main()
