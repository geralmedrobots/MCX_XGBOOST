import torch
import torch.nn as nn
import torch.nn.functional as F

# pip install torch torchvision


class SimpleSpectralCNN(nn.Module):
    """
    Input:  (B, 6, 1000, 1000)  -> 6 wavelengths as channels
    Output: (B, num_targets)    -> e.g., oxygenation, hydration, etc.
    """

    def __init__(self, num_targets: int = 2):
        super().__init__()

        # Stem
        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1),  # 1000 -> 500 (60 -> 30)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Downsampling blocks
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 500 -> 250 (30 -> 15)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 250 -> 125 (15 -> 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),  # 125 -> 63 (8 -> 4)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Head: global pooling + MLP regression
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_targets),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Global average pooling: (B, 256, H, W) -> (B, 256)
        x = x.mean(dim=(2, 3))
        y = self.head(x)
        return y


# Quick shape test
if __name__ == "__main__":
    model = SimpleSpectralCNN(
        num_targets=3
    )  # e.g., oxygenation, hydration, blood_volume
    dummy = torch.randn(2, 6, 60, 60)  # batch=2
    out = model(dummy)
    print(out.shape)  # torch.Size([2, 3])
