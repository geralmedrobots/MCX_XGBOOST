import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

from model import SimpleSpectralCNN


class SkinSpectralDataset(Dataset):
    """Lazy-load .npy cubes and parse targets from filename."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npy"))
        if not self.files:
            raise FileNotFoundError(f"No .npy files found in {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        fpath = self.files[idx]
        cube = np.load(fpath)  # (6, 60, 60)
        targets = self._parse_targets(fpath.stem)
        x = torch.from_numpy(cube).float()
        y = torch.as_tensor(targets, dtype=torch.float32)
        return x, y

    @staticmethod
    def _parse_targets(stem: str) -> list[float]:
        # Expected pattern: s_..._c_..._b_..._m_..._p_..._w1_..._w2_..._w3_..._w4_..._w5_...
        parts = stem.split("_")
        values = {}
        for i in range(0, len(parts) - 1, 2):
            key, val = parts[i], parts[i + 1]
            values[key] = float(val)

        ordered_keys = ["s", "c", "b", "m", "p", "w1", "w2", "w3", "w4", "w5"]
        return [values[k] for k in ordered_keys]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Resolve relative to this file so cwd does not matter
    data_dir = Path(__file__).resolve().parent.parent / "xgboost_skin" / "no_fat"

    dataset = SkinSpectralDataset(data_dir)
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = SimpleSpectralCNN(num_targets=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()  # switch to HuberLoss if needed

    model.train()
    for epoch in range(10):
        total = 0.0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total += loss.item() * xb.size(0)

        print(f"epoch={epoch}  loss={total/len(loader.dataset):.6f}")

    # Save trained weights
    ckpt_path = Path(__file__).resolve().parent / "simple_spectral_cnn.pth"
    torch.save({"model_state": model.state_dict()}, ckpt_path)
    print(f"saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
