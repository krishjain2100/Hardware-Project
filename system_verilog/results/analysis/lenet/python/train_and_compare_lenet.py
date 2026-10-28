#!/usr/bin/env python3
"""Train FP32 LeNet and compare it with a Python-only INT8 version.

The INT8 model is derived from the trained FP32 checkpoint. No HDL or HDL
memory files are used. Activations use fixed calibration scales collected
from the training set, INT32-style accumulation, integer bias conversion,
power-of-two requantization, rounding, saturation, and ReLU.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor


NUM_CLASSES = 10
IMAGE_SIZE = 32
INPUT_SCALE = 1.0 / 15.0
QMIN, QMAX = -128, 127


class LeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def prepare_images(images: Tensor) -> Tensor:
    quantized = torch.floor(images * 15.0 + 0.5) / 15.0
    result = torch.zeros((images.shape[0], 1, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    result[:, :, 2:30, 2:30] = quantized
    return result


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    correct = total = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(prepare_images(images).to(device)).argmax(1).cpu()
            correct += int((predictions == labels).sum())
            total += labels.numel()
    return correct / total


def train_model(
    model: LeNet, loader: DataLoader, epochs: int, device: torch.device
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        seen = 0
        running_loss = 0.0
        for images, labels in loader:
            logits = model(prepare_images(images).to(device))
            loss = loss_fn(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.numel()
            seen += labels.numel()
        print(f"epoch {epoch}/{epochs}: loss={running_loss / seen:.5f}")


def signed_quantize(values: Tensor, scale: float) -> Tensor:
    return torch.clamp(torch.round(values / scale), QMIN, QMAX).to(torch.int64)


def choose_scale(values: Tensor) -> float:
    maximum = float(values.detach().abs().max())
    return max(maximum / 127.0, 1e-12)


def requantize(acc: Tensor, input_scale: float, weight_scale: float, output_scale: float) -> Tensor:
    ratio = input_scale * weight_scale / output_scale
    shift = 24
    multiplier = max(1, int(round(ratio * (1 << shift))))
    product = acc * multiplier
    product = torch.where(product >= 0, product + (1 << (shift - 1)), product)
    return torch.div(product, 1 << shift, rounding_mode="floor")


class Int8LeNet:
    """Fixed-scale integer inference derived from one FP32 LeNet checkpoint."""

    def __init__(self, model: LeNet, calibration: dict[str, float]) -> None:
        self.scales = calibration
        self.weights: dict[str, Tensor] = {}
        self.biases: dict[str, Tensor] = {}
        for name in ("conv1", "conv2", "conv3", "fc1", "fc2"):
            layer = getattr(model, name)
            weight_scale = choose_scale(layer.weight)
            self.scales[f"{name}.weight"] = weight_scale
            self.weights[name] = signed_quantize(layer.weight.detach().cpu(), weight_scale)
            self.biases[name] = torch.round(
                layer.bias.detach().cpu()
                / (self.scales[f"{name}.input"] * weight_scale)
            ).to(torch.int64)

    def _layer(
        self, name: str, values: Tensor, linear: bool, quantize_output: bool = True
    ) -> Tensor:
        values = values.to(torch.int64)
        weights = self.weights[name]
        bias = self.biases[name].to(values.device)
        if linear:
            accum = F.linear(values.to(torch.float32), weights.to(torch.float32)).round().to(torch.int64)
        else:
            accum = F.conv2d(values.to(torch.float32), weights.to(torch.float32)).round().to(torch.int64)
        accum = accum + bias.reshape((1, -1) + (1,) * (accum.ndim - 2))
        if not quantize_output:
            return accum
        output = requantize(
            accum,
            self.scales[f"{name}.input"],
            self.scales[f"{name}.weight"],
            self.scales[f"{name}.output"],
        )
        return torch.clamp(output, QMIN, QMAX).to(torch.int64)

    def __call__(self, images: Tensor) -> Tensor:
        values = torch.round(images * 15.0).to(torch.int64)
        values = self._layer("conv1", values, False).clamp_min(0)
        values = F.max_pool2d(values.to(torch.float32), 2).to(torch.int64)
        values = self._layer("conv2", values, False).clamp_min(0)
        values = F.max_pool2d(values.to(torch.float32), 2).to(torch.int64)
        values = self._layer("conv3", values, False).clamp_min(0)
        values = values.flatten(1)
        values = self._layer("fc1", values, True).clamp_min(0)
        return self._layer("fc2", values, True, quantize_output=False)


def calibrate(model: LeNet, loader: DataLoader, device: torch.device) -> dict[str, float]:
    maxima: dict[str, float] = {}
    hooks = []

    def capture(name: str):
        def hook(_module: nn.Module, _inputs: tuple[Tensor, ...], output: Tensor) -> None:
            maxima[name] = max(maxima.get(name, 0.0), float(output.detach().abs().max()))
        return hook

    for name in ("conv1", "conv2", "conv3", "fc1", "fc2"):
        hooks.append(getattr(model, name).register_forward_hook(capture(f"{name}.output")))
    model.eval()
    with torch.inference_mode():
        for images, _ in loader:
            model(prepare_images(images).to(device))
    for hook in hooks:
        hook.remove()

    scales = {"conv1.input": INPUT_SCALE}
    for name in ("conv1", "conv2", "conv3", "fc1", "fc2"):
        scales[f"{name}.output"] = max(maxima.get(f"{name}.output", 1.0) / 127.0, 1e-12)
    for previous, current in (
        ("conv1", "conv2"), ("conv2", "conv3"), ("conv3", "fc1"), ("fc1", "fc2")
    ):
        scales[f"{current}.input"] = scales[f"{previous}.output"]
    return scales


def write_matrix(path: Path, labels: list[int], predictions: list[int]) -> None:
    matrix = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for label, prediction in zip(labels, predictions):
        matrix[label][prediction] += 1
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class"] + list(range(NUM_CLASSES)))
        for index, row in enumerate(matrix):
            writer.writerow([index] + row)


def plot_confusion_matrices(
    output_dir: Path,
    labels: list[int],
    fp32_predictions: list[int],
    int8_predictions: list[int],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required to generate confusion_matrices.png"
        ) from exc

    def make_matrix(predictions: list[int]) -> list[list[int]]:
        matrix = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
        for label, prediction in zip(labels, predictions):
            matrix[label][prediction] += 1
        return matrix

    fp32_matrix = make_matrix(fp32_predictions)
    int8_matrix = make_matrix(int8_predictions)
    comparison_matrix = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for fp32, int8 in zip(fp32_predictions, int8_predictions):
        comparison_matrix[fp32][int8] += 1

    matrices = [
        ("FP32: true class vs prediction", fp32_matrix, "Blues"),
        ("INT8: true class vs prediction", int8_matrix, "Oranges"),
        (
            "FP32 prediction vs INT8 prediction",
            comparison_matrix,
            "Greens",
        ),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(19, 5.8), constrained_layout=True)
    for axis, (title, matrix, color_map) in zip(axes, matrices):
        image = axis.imshow(matrix, interpolation="nearest", cmap=color_map)
        axis.set_title(title)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class" if axis is not axes[2] else "FP32 predicted class")
        axis.set_xticks(range(NUM_CLASSES))
        axis.set_yticks(range(NUM_CLASSES))
        threshold = max(max(row) for row in matrix) / 2.0
        for row in range(NUM_CLASSES):
            for column in range(NUM_CLASSES):
                value = matrix[row][column]
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                    fontsize=8,
                )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    figure.suptitle("LeNet FP32 vs Python-only INT8 on MNIST test set")
    figure.savefig(output_dir / "confusion_matrices.png", dpi=180)
    plt.close(figure)


def evaluate_predictions(model: nn.Module | Int8LeNet, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    predictions: list[int] = []
    labels: list[int] = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            if isinstance(model, Int8LeNet):
                logits = model(prepare_images(images))
            else:
                logits = model(prepare_images(images).to(device)).cpu()
            predictions.extend(logits.argmax(1).tolist())
            labels.extend(batch_labels.tolist())
    return labels, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = MNIST(args.mnist_root, train=True, transform=ToTensor(), download=args.download)
    test_set = MNIST(args.mnist_root, train=False, transform=ToTensor(), download=args.download)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=0)
    calibration_loader = DataLoader(train_set, args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, args.batch_size, shuffle=False, num_workers=0)

    model = LeNet().to(device)
    train_model(model, train_loader, args.epochs, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "lenet_fp32.pt"
    torch.save(model.state_dict(), checkpoint)

    fp32_accuracy = accuracy(model, test_loader, device)
    calibration = calibrate(model, calibration_loader, device)
    int8_model = Int8LeNet(model, calibration)
    torch.save(
        {
            "weights": int8_model.weights,
            "biases": int8_model.biases,
            "scales": int8_model.scales,
            "source_checkpoint": str(checkpoint),
        },
        args.output_dir / "lenet_int8.pt",
    )
    labels, fp32_predictions = evaluate_predictions(model, test_loader, device)
    _, int8_predictions = evaluate_predictions(int8_model, test_loader, device)

    write_matrix(args.output_dir / "fp32_confusion_matrix.csv", labels, fp32_predictions)
    write_matrix(args.output_dir / "int8_confusion_matrix.csv", labels, int8_predictions)
    comparison = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for fp32, int8 in zip(fp32_predictions, int8_predictions):
        comparison[fp32][int8] += 1
    with (args.output_dir / "fp32_vs_int8_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fp32_predicted_class"] + list(range(NUM_CLASSES)))
        for index, row in enumerate(comparison):
            writer.writerow([index] + row)
    plot_confusion_matrices(
        args.output_dir, labels, fp32_predictions, int8_predictions
    )

    fp32_correct = sum(a == b for a, b in zip(labels, fp32_predictions))
    int8_correct = sum(a == b for a, b in zip(labels, int8_predictions))
    metrics = {
        "samples": len(labels),
        "fp32_accuracy": fp32_correct / len(labels),
        "int8_accuracy": int8_correct / len(labels),
        "accuracy_loss_percentage_points": (int8_correct - fp32_correct) / len(labels) * 100.0,
        "prediction_disagreement_count": sum(a != b for a, b in zip(fp32_predictions, int8_predictions)),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "quantization": "symmetric per-tensor INT8 weights, fixed calibrated activation scales, INT32-style accumulation, integer bias and power-of-two requantization",
        "calibration_scales": calibration,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
