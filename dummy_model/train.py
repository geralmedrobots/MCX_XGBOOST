import torch
from model import SimpleSpectralCNN
from torch.utils.data import DataLoader, TensorDataset

model = SimpleSpectralCNN(num_targets=2).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
loss_fn = torch.nn.MSELoss()  # you can switch to HuberLoss

# Example dataset placeholders


if __name__ == "__main__":

    X = torch.randn(200, 6, 1000, 1000)
    Y = torch.randn(200, 2)

    loader = DataLoader(TensorDataset(X, Y), batch_size=2, shuffle=True, num_workers=0)

    model.train()
    for epoch in range(10):
        total = 0.0
        for xb, yb in loader:
            xb = xb.cuda(non_blocking=True)
            yb = yb.cuda(non_blocking=True)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total += loss.item() * xb.size(0)

        print(f"epoch={epoch}  loss={total/len(loader.dataset):.6f}")
