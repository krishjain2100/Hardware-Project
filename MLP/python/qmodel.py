"""Shared model definitions for the Fashion-MNIST MLP (784-256-128-10).

- MLP       : float PyTorch model used for training.
- QuantMLP  : bit-exact integer model of the hardware (int8 activations/weights,
              int32 bias/accumulators, mult+shift requantization). This is the
              golden reference the RTL is compared against.
"""
import os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")
MEM_DIR = os.path.join(ROOT, "mem")
OUT_DIR = os.path.join(ROOT, "out")

DIMS = (784, 256, 128, 10)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

IN_QMAX = 127  # input pixels quantized to [0, 127], scale 1/127


class MLP(nn.Module):
    def __init__(self, dims=DIMS):
        super().__init__()
        self.fc1 = nn.Linear(dims[0], dims[1])
        self.fc2 = nn.Linear(dims[1], dims[2])
        self.fc3 = nn.Linear(dims[2], dims[3])

    def forward(self, x, return_hidden=False):
        x = x.flatten(1)
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        out = self.fc3(h2)
        if return_hidden:
            return h1, h2, out
        return out


def load_fmnist(train):
    from torchvision import datasets
    ds = datasets.FashionMNIST(DATA_DIR, train=train, download=True)
    return ds.data, ds.targets  # uint8 [N,28,28], int64 [N]


def quantize_input(img_u8):
    """uint8 pixels [N,28,28] -> int64 [N,784] in [0,127] = round(p*127/255) (no ties possible)."""
    p = img_u8.reshape(img_u8.shape[0], -1).long()
    return (p * IN_QMAX + 127) // 255


def input_to_float(xq):
    """Float view of the quantized input (what the float model is trained on)."""
    return xq.float() / IN_QMAX


class QuantMLP:
    """Integer-only inference, identical arithmetic to the RTL.

    hidden layer l: acc = x_q . W_q^T + b_q            (int32)
                    y_q = clamp((acc*M + 2^(S-1)) >>> S, 0, 127)   (ReLU fused into clamp)
    last layer    : logits = acc                         (int32)
    """

    def __init__(self, qp):
        self.W = [w.long() for w in qp["W"]]
        self.b = [b.long() for b in qp["b"]]
        self.M = list(qp["M"])
        self.S = list(qp["S"])

    def forward(self, xq):
        a = xq.long()
        outs = []
        n_layers = len(self.W)
        for l in range(n_layers):
            acc = a @ self.W[l].T + self.b[l]
            if l < n_layers - 1:
                y = (acc * self.M[l] + (1 << (self.S[l] - 1))) >> self.S[l]
                a = y.clamp(0, 127)
                outs.append(a)
            else:
                outs.append(acc)
        return outs  # [h1_q, h2_q, logits_int32]

    __call__ = forward
