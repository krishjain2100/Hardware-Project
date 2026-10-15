"""Train the float 784-256-128-10 MLP on Fashion-MNIST (only needed once)."""
import os
import torch
import torch.nn.functional as F
from qmodel import MLP, MODEL_DIR, load_fmnist, quantize_input, input_to_float

EPOCHS = 20
BATCH = 128
LR = 1e-3


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def main():
    torch.manual_seed(0)
    xtr_u8, ytr = load_fmnist(train=True)
    xte_u8, yte = load_fmnist(train=False)
    # Train on exactly the input values the hardware sees (x_q / 127)
    xtr = input_to_float(quantize_input(xtr_u8))
    xte = input_to_float(quantize_input(xte_u8))

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    n = xtr.shape[0]
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
        sched.step()
        print(f"epoch {epoch + 1:2d}  loss {total / n:.4f}  test acc {accuracy(model, xte, yte) * 100:.2f}%")

    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "mlp_fp32.pt")
    torch.save(model.state_dict(), path)
    print("saved", path)


if __name__ == "__main__":
    main()
