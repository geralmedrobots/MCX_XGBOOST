import torch
from pathlib import Path
from torch.utils.data import DataLoader

from model import SimpleSpectralCNN
from train import SkinSpectralDataset


def main():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	data_dir = Path(__file__).resolve().parent.parent / "xgboost_skin" / "no_fat"
	ckpt_path = Path(__file__).resolve().parent / "simple_spectral_cnn.pth"

	dataset = SkinSpectralDataset(data_dir)
	loader = DataLoader(
		dataset,
		batch_size=8,
		shuffle=False,
		num_workers=0,
		pin_memory=device.type == "cuda",
	)

	model = SimpleSpectralCNN(num_targets=10).to(device)
	ckpt = torch.load(ckpt_path, map_location=device)
	model.load_state_dict(ckpt["model_state"])
	model.eval()

	mse_total = 0.0
	mae_total = 0.0
	count = 0
	examples = []  # hold a few (target, pred) pairs for display

	with torch.no_grad():
		for xb, yb in loader:
			xb = xb.to(device, non_blocking=True)
			yb = yb.to(device, non_blocking=True)

			pred = model(xb)

			mse_total += torch.nn.functional.mse_loss(pred, yb, reduction="sum").item()
			mae_total += torch.nn.functional.l1_loss(pred, yb, reduction="sum").item()
			count += yb.numel()

			if len(examples) < 5:  # log a few samples
				for t_row, p_row in zip(yb, pred):
					if len(examples) >= 5:
						break
					examples.append((t_row.detach().cpu(), p_row.detach().cpu()))

	mse = mse_total / count
	mae = mae_total / count
	rmse = mse ** 0.5

	print(f"Eval on {len(dataset)} samples | MSE={mse:.6f} RMSE={rmse:.6f} MAE={mae:.6f}")

	if examples:
		print("\nSample predictions (target -> pred):")
		for idx, (t_row, p_row) in enumerate(examples, start=1):
			t_list = [round(v, 4) for v in t_row.tolist()]
			p_list = [round(v, 4) for v in p_row.tolist()]
			print(f"{idx}: {t_list} -> {p_list}")


if __name__ == "__main__":
	main()
