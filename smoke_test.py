import torch
from ddfu_net import DDFUNet
from ddfu_net.fft import fft2c

B, H, W = 1, 128, 128
img = torch.randn(B, 2, H, W)
k = fft2c(img)
mask = (torch.rand(B, 1, H, W) < 0.1).float()
y = k * mask
model = DDFUNet(num_stages=2, feat_ch=8)
out = model(y, mask)
print("Output shape:", out.shape)
print("OK")
