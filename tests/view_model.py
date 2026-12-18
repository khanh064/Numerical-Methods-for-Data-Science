from pathlib import Path
from torchvision.models import resnet18
import numpy as np
import torch

MODEL_PATH = Path("data/resnet18_fp32.pt")

def view_structure() -> None:
	state = torch.load(MODEL_PATH, map_location = "cpu", weights_only = True)

	print(type(state))
	print(f"Tổng số tensor: {len(state)}")
	for name, tensor in state.items():
		if "weight" in name and tensor.ndim >= 2:
			print(f"{name:30s} | shape={str(tuple(tensor.shape)):18s} | dtype={tensor.dtype}")

def view_weight() -> None:
	state = torch.load(MODEL_PATH, map_location = "cpu", weights_only = True)

	W_fc = state["fc.weight"].numpy().astype(np.float32)
	b_fc = state["fc.bias"].numpy().astype(np.float32)

	W_conv = state["layer4.0.conv1.weight"].numpy().astype(np.float32)
	W_conv_flat = W_conv.reshape(W_conv.shape[0], -1)

	print("fc:", W_fc.shape, "min/max:", W_fc.min(), W_fc.max())
	print("conv_flat:", W_conv_flat.shape, "min/max:", W_conv_flat.min(), W_conv_flat.max())

def eval() -> None:
	model = resnet18(weights = None)
	state = torch.load(MODEL_PATH, map_location = "cpu", weights_only = True)
	model.load_state_dict(state)
	model.eval()

	W = model.fc.weight.detach().numpy()
	print(f"fc.weight -> mean = {W.mean():.10f}, std = {W.std():.6f}, abs_max = {abs(W).max():.6f}")

if __name__ == "__main__":
	view_structure()
	view_weight()
	eval()