from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
import xgboost as xgb
from extract_features import extract_features

MODEL_JOBLIB = Path("xgboost_skin/model/xgb_skin_qe.joblib")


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


def predict_sto2_chb_blood(
    images: np.ndarray, model_path: Path = MODEL_JOBLIB
) -> np.ndarray:
    """Return predictions (N, 10) = [sto2, chb, blood, mel, p, w1, w2, w3, w4, w5]."""
    model: xgb.XGBRegressor = load(model_path)
    X = np.stack([extract_features(img) for img in images], axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    preds = model.predict(X)
    return preds


def parse_actual_from_filename(path: Path) -> np.ndarray:
    """Parse ground truth sto, cHb, blood, and mel from filename like ...sto_0.7_c_150_blood_0.1_mel_0.2.npy."""
    stem = path.stem  # drop extension to avoid consuming trailing .npy
    pattern = re.search(
        r"s_([0-9.+\-eE]+)_c_([0-9.+\-eE]+)_b_([0-9.+\-eE]+)_m_([0-9.+\-eE]+)_p_([0-9.+\-eE]+)_w1_([0-9.+\-eE]+)_w2_([0-9.+\-eE]+)_w3_([0-9.+\-eE]+)_w4_([0-9.+\-eE]+)_w5_([0-9.+\-eE]+)",
        stem,
    )
    # pattern = re.search(
    #     r"sto_([0-9.+\-eE]+)_c_([0-9.+\-eE]+)_blood_([0-9.+\-eE]+)",
    #     stem,
    # )
    if not pattern:
        raise ValueError(
            f"Cannot parse sto/c/blood/mel/p/w1/w2/w3/w4/w5 from filename: {path.name}"
        )
    sto_val = float(pattern.group(1))
    c_val = float(pattern.group(2))
    blood_val = float(pattern.group(3))
    mel_val = float(pattern.group(4))
    p_val = float(pattern.group(5))
    w1_val = float(pattern.group(6))
    w2_val = float(pattern.group(7))
    w3_val = float(pattern.group(8))
    w4_val = float(pattern.group(9))
    w5_val = float(pattern.group(10))
    # blood_val = 0.3
    # p_val = 0.04
    # mel_val = 0.02
    # w1_val = 0.05
    # w2_val = 0.2
    # w3_val = 0.5
    # w4_val = 0.6
    # w5_val = 0.7
    return np.array(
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
        ],
        dtype=np.float32,
    )


def main():
    mae_per_model = {}
    # iterate over every model with names xgb_skin_qe_{i}.joblib where i is the number of training samples, and print errors
    # iterate over the models in ascending order of training samples (i) to see how error decreases with more training data
    for m in [Path("xgboost_skin/model/no_fat.joblib")]:
        folders = (
            # Path("xgboost_skin\\qe_dataset"), 
            Path("xgboost_skin\\no_fat_samples"),
        )
        errors = []

        vars = np.array(
            [
                [0.4, 1.0],  # StO2
                [70.0, 200.0],  # cHb (g/L)
                [0.0, 0.5],  # ublood (fraction of blood in ubn)
                [0.0, 0.4],  # mel (fraction of melanin in epidermis)
                [0.0, 0.1],  # fraction of blood in pap
                [
                    0.0,
                    1.0,
                ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
                [
                    0.0,
                    1.0,
                ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
                [
                    0.0,
                    1.0,
                ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
                [
                    0.0,
                    1.0,
                ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
                [
                    0.0,
                    1.0,
                ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
                # [0.0, 1.0],  # fraction of fat in layer X (5 layers: corn, epi, pap, ubn, ret)
            ]
        )

        for folder in folders[:]:
            # Sort files numerically by ground-truth StO2 parsed from filename (avoids lexicographic mis-order like 0.0101 before 0)
            files = sorted(
                folder.glob("*.npy"), key=lambda p: parse_actual_from_filename(p)[0]
            )

            reals = []
            preds = []
            fnames = []
            print(f"Using model: {m.name}")
            print(f"Evaluating {len(files)} files in {folder}...\n")
            for f in files:
                images = load_images(f)
                pred = predict_sto2_chb_blood(images, m)[0]
                real = parse_actual_from_filename(f)
                # err = pred - real
                reals.append(real)
                preds.append(pred)
                fnames.append(f.name)

                # print(f"File: {f.name}")
                # print(f"  Actual:      {real}")
                # print(f"  Prediction:  {pred}")
                # print(f"  Error:       {err}")
                # print("")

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
            idx_blood = abs_residuals[:, 2].argmax()
            idx_mel = abs_residuals[:, 3].argmax()
            idx_p = abs_residuals[:, 4].argmax()
            idx_w1 = abs_residuals[:, 5].argmax()
            idx_w2 = abs_residuals[:, 6].argmax()
            idx_w3 = abs_residuals[:, 7].argmax()
            idx_w4 = abs_residuals[:, 8].argmax()
            idx_w5 = abs_residuals[:, 9].argmax()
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
            print("RRMAE:")
            print(mean_abs_error / (vars[:, 1] - vars[:, 0]))
            mae_per_model[m.name] = mean_abs_error / (vars[:, 1] - vars[:, 0])
            print("")
            print(
                f"Max StO2 abs error: {abs_residuals[idx_sto,0]}  file={fnames[idx_sto]}  real={reals[idx_sto,0]}  pred={preds[idx_sto,0]}"
            )
            print(
                f"Max cHb abs error:  {abs_residuals[idx_chb,1]}  file={fnames[idx_chb]}  real={reals[idx_chb,1]}  pred={preds[idx_chb,1]}"
            )
            print(
                f"Max blood abs error: {abs_residuals[idx_blood,2]}  file={fnames[idx_blood]}  real={reals[idx_blood,2]}  pred={preds[idx_blood,2]}"
            )
            print(
                f"Max mel abs error: {abs_residuals[idx_mel,3]}  file={fnames[idx_mel]}  real={reals[idx_mel,3]}  pred={preds[idx_mel,3]}"
            )
            print(
                f"Max p abs error: {abs_residuals[idx_p,4]}  file={fnames[idx_p]}  real={reals[idx_p,4]}  pred={preds[idx_p,4]}"
            )
            print(
                f"Max w1 abs error: {abs_residuals[idx_w1,5]}  file={fnames[idx_w1]}  real={reals[idx_w1,5]}  pred={preds[idx_w1,5]}"
            )
            print(
                f"Max w2 abs error: {abs_residuals[idx_w2,6]}  file={fnames[idx_w2]}  real={reals[idx_w2,6]}  pred={preds[idx_w2,6]}"
            )
            print(
                f"Max w3 abs error: {abs_residuals[idx_w3,7]}  file={fnames[idx_w3]}  real={reals[idx_w3,7]}  pred={preds[idx_w3,7]}"
            )
            print(
                f"Max w4 abs error: {abs_residuals[idx_w4,8]}  file={fnames[idx_w4]}  real={reals[idx_w4,8]}  pred={preds[idx_w4,8]}"
            )
            print(
                f"Max w5 abs error: {abs_residuals[idx_w5,9]}  file={fnames[idx_w5]}  real={reals[idx_w5,9]}  pred={preds[idx_w5,9]}"
            )
            print(
                f"Worst avg abs error: {mean_abs_per_sample[idx_mean]}  file={fnames[idx_mean]}  real={reals[idx_mean]}  pred={preds[idx_mean]}  residuals={residuals[idx_mean]}"
            )
            print("\n\n")

    plot_mae(mae_per_model)

def plot_mae(mae_per_model: dict):
    """Plot absolute MAE per target vs training sample count using stored MAEs."""

    ordered = sorted(mae_per_model.items(), key=lambda kv: int(kv[0].split("_")[-1].split(".")[0]))
    if not ordered:
        print("No MAE data to plot.")
        return

    sample_counts = [int(name.split("_")[-1].split(".")[0]) for name, _ in ordered]
    mae_mat = np.stack([mae for _, mae in ordered], axis=0)

    labels = ["StO2", "cHb", "blood", "mel", "p", "w1", "w2", "w3", "w4", "w5"]

    plt.figure(figsize=(10, 6))
    for i, label in enumerate(labels):
        plt.plot(sample_counts, mae_mat[:, i], label=label)

    plt.xticks(sample_counts, sample_counts)
    plt.xlabel("Number of training samples")
    plt.ylabel("MAE")
    plt.legend()
    plt.tight_layout()
    plt.show()

            # # cHb MAE per real-value bin (100 to 200 in steps of 5)
            # bin_edges = np.arange(70, 200 + 5, 5)  # 70.00-200.00 inclusive, no 205 bin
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

        # if len(errors) > 1:
        #     print("\n\nSummary of errors across folders:")
        #     base_mae = errors[0][1]
        #     base_smape = errors[0][3]
        #     eps = 1e-12  # avoid division by zero when baseline is zero
        #     for idx, e in enumerate(errors):
        #         folder, mae, rmse, smape = e
        #         print("")
        #         print(f"Folder: {folder}")
        #         print(
        #             f"  MAE:  StO2={mae[0]:.4f}  cHb={mae[1]:.4f}  blood={mae[2]:.4f}  mel={mae[3]:.4f}, p={mae[4]:.4f}, w1={mae[5]:.4f}, w2={mae[6]:.4f}, w3={mae[7]:.4f}, w4={mae[8]:.4f}, w5={mae[9]:.4f}"
        #         )
        #         print(
        #             f"  RMSE: StO2={rmse[0]:.4f}  cHb={rmse[1]:.4f}  blood={rmse[2]:.4f}  mel={rmse[3]:.4f}, p={rmse[4]:.4f}, w1={rmse[5]:.4f}, w2={rmse[6]:.4f}, w3={rmse[7]:.4f}, w4={rmse[8]:.4f}, w5={rmse[9]:.4f}"
        #         )
        #         print(
        #             f"  SMAPE: StO2={smape[0]:.4f}  cHb={smape[1]:.4f}  blood={smape[2]:.4f}  mel={smape[3]:.4f} p={smape[4]:.4f}  w1={smape[5]:.4f}  w2={smape[6]:.4f}  w3={smape[7]:.4f}  w4={smape[8]:.4f}  w5={smape[9]:.4f}"
        #         )
        #         print(
        #             f"  Range relative error: StO2={mae[0]/(vars[0,1]-vars[0,0]+eps):.2%}  cHb={mae[1]/(vars[1,1]-vars[1,0]+eps):.2%}  blood={mae[2]/(vars[2,1]-vars[2,0]+eps):.2%}  mel={mae[3]/(vars[3,1]-vars[3,0]+eps):.2%} p={mae[4]/(vars[4,1]-vars[4,0]+eps):.2%} w1={mae[5]/(vars[5,1]-vars[5,0]+eps):.2%} w2={mae[6]/(vars[6,1]-vars[6,0]+eps):.2%} w3={mae[7]/(vars[7,1]-vars[7,0]+eps):.2%} w4={mae[8]/(vars[8,1]-vars[8,0]+eps):.2%} w5={mae[9]/(vars[9,1]-vars[9,0]+eps):.2%}"
        #         )
        #         if idx > 0:
        #             inc_sto2 = (mae[0]) / (base_mae[0] + eps)
        #             inc_chb = (mae[1]) / (base_mae[1] + eps)
        #             inc_blood = (mae[2]) / (base_mae[2] + eps)
        #             inc_mel = (mae[3]) / (base_mae[3] + eps)
        #             inc_p = (mae[4]) / (base_mae[4] + eps)
        #             inc_w1 = (mae[5]) / (base_mae[5] + eps)
        #             inc_w2 = (mae[6]) / (base_mae[6] + eps)
        #             inc_w3 = (mae[7]) / (base_mae[7] + eps)
        #             inc_w4 = (mae[8]) / (base_mae[8] + eps)
        #             inc_w5 = (mae[9]) / (base_mae[9] + eps)
        #             smape_inc_sto2 = smape[0] - base_smape[0]
        #             smape_inc_chb = smape[1] - base_smape[1]
        #             smape_inc_blood = smape[2] - base_smape[2]
        #             smape_inc_mel = smape[3] - base_smape[3]
        #             smape_inc_p = smape[4] - base_smape[4]
        #             smape_inc_w1 = smape[5] - base_smape[5]
        #             smape_inc_w2 = smape[6] - base_smape[6]
        #             smape_inc_w3 = smape[7] - base_smape[7]
        #             smape_inc_w4 = smape[8] - base_smape[8]
        #             smape_inc_w5 = smape[9] - base_smape[9]
        #             print(
        #                 f"  MAE increase vs first: StO2={inc_sto2:.2f}x  cHb={inc_chb:.2f}x  blood={inc_blood:.2f}x  mel={inc_mel:.2f}x  p={inc_p:.2f}x  w1={inc_w1:.2f}x  w2={inc_w2:.2f}x  w3={inc_w3:.2f}x  w4={inc_w4:.2f}x  w5={inc_w5:.2f}x"
        #             )
        #             print(
        #                 f"  SMAPE absolute increase vs first: StO2={smape_inc_sto2:.4f}  cHb={smape_inc_chb:.4f}  blood={smape_inc_blood:.4f}  mel={smape_inc_mel:.4f}  p={smape_inc_p:.4f}  w1={smape_inc_w1:.4f}  w2={smape_inc_w2:.4f}  w3={smape_inc_w3:.4f}  w4={smape_inc_w4:.4f}  w5={smape_inc_w5:.4f}"
        #             )
        #         print("")


if __name__ == "__main__":
    main()
