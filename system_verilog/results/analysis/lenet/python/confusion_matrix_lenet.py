#!/usr/bin/env python3
"""Compare FP32 LeNet and hardware-faithful INT8 LeNet on MNIST samples.

The active RTL LeNet path expects a 32x32 single-channel image.  MNIST's
28x28 uint8 image is therefore converted exactly as in gen_lenet_golden.py:

    q = round_half_up(pixel * 15 / 255)
    q is placed in the center of a zero-filled 32x32 image.

For FP32 evaluation, q is dequantized to q / 15.0 before it is passed to the
model.  This makes the FP32 and INT8/HDL evaluations use the same spatial
input and the same quantized information.

The INT8 path loads the packed weight files consumed by the RTL and executes
the same integer topology in Python.  It applies signed INT8 weights and
activations, INT32 accumulation, INT8 saturation/ReLU, and the RTL's
round-half-up requantization rule.  With the current LeNet parameters
(multiplier=1, shift=0), requantization is identity but the implementation is
kept explicit.

An optional HDL result file can also be checked.  It must be a CSV with:

    index,prediction

It may also contain label and ten logits:

    index,label,prediction,logit_0,...,logit_9

If logits are supplied, prediction is recomputed from the logits and the
prediction column is checked against that argmax.  This prevents a stale or
incorrect prediction column from silently entering the comparison.

Example:

    python confusion_matrix_lenet.py ^
      --checkpoint checkpoints/lenet_fp32.pt ^
      --mnist-root data ^
      --int8-mem-dir mem ^
      --output-dir results/fp32_vs_int8

The script writes:

    fp32_confusion_matrix.csv
    int8_confusion_matrix.csv
    fp32_vs_int8_confusion_matrix.csv
    per_sample_comparison.csv
    metrics.json

The first two matrices are indexed by true class (rows) and predicted class
(columns).  The third is indexed by FP32 prediction (rows) and INT8
prediction (columns).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset


NUM_CLASSES = 10
IMAGE_SIZE = 32
QUANT_LEVELS = 15
INT8_MIN = -128
INT8_MAX = 127
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


class LeNetFP32(nn.Module):
    """FP32 counterpart of the active RTL LeNet topology."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.conv3 = nn.Conv2d(16, 120, kernel_size=5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, NUM_CLASSES)

    def forward(self, x: Tensor) -> Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        x = torch.relu(self.conv3(x))
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


@dataclass(frozen=True)
class Int8Result:
    index: int
    prediction: int
    label: int | None
    logits: tuple[int, ...] | None


def quantize_and_pad(image: Tensor) -> Tensor:
    """Match gen_lenet_golden.py's uint8 -> 0..15 -> centered 32x32 path."""
    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]
    if image.shape != (28, 28):
        raise ValueError(f"expected a 28x28 MNIST image, got {tuple(image.shape)}")

    quantized = torch.floor(image * QUANT_LEVELS + 0.5) / QUANT_LEVELS
    padded = torch.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    padded[2:30, 2:30] = quantized
    return padded.unsqueeze(0)


def signed_wrap(value: int, bits: int) -> int:
    """Return value represented as a two's-complement signed integer."""
    modulus = 1 << bits
    value &= modulus - 1
    sign = 1 << (bits - 1)
    return value - modulus if value & sign else value


def saturate_int8(value: int) -> int:
    return max(INT8_MIN, min(INT8_MAX, value))


def requantize_int8(value: int, mult: int = 1, shift: int = 0) -> int:
    """Match post_proc.sv: multiply, round half up, arithmetic shift, saturate."""
    product = signed_wrap(value, 32) * signed_wrap(mult, 17)
    if shift:
        product += 1 << (shift - 1)
        product >>= shift
    return saturate_int8(signed_wrap(product, 48))


def load_packed_matrix(path: Path, rows: int, cols: int, lanes: int = 16) -> list[list[int]]:
    """Load the output-group/reduction/lane layout written by gen_lenet_golden."""
    groups = (cols + lanes - 1) // lanes
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    expected = groups * rows
    if len(lines) != expected:
        raise ValueError(f"{path}: expected {expected} packed rows, found {len(lines)}")
    matrix = [[0] * cols for _ in range(rows)]
    line_index = 0
    for group in range(groups):
        for reduction in range(rows):
            word = lines[line_index]
            line_index += 1
            if len(word) != lanes * 2:
                raise ValueError(f"{path}: row has {len(word)} hex digits, expected {lanes * 2}")
            for lane in range(lanes):
                column = group * lanes + lane
                byte = int(word[(lanes - 1 - lane) * 2:(lanes - lane) * 2], 16)
                if byte >= 128:
                    byte -= 256
                if column < cols:
                    matrix[reduction][column] = byte
    return matrix


def load_packed_bias(path: Path, length: int, lanes: int = 16) -> list[int]:
    groups = (length + lanes - 1) // lanes
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) != groups:
        raise ValueError(f"{path}: expected {groups} packed rows, found {len(lines)}")
    values = [0] * length
    for group, word in enumerate(lines):
        if len(word) != lanes * 8:
            raise ValueError(f"{path}: row has {len(word)} hex digits, expected {lanes * 8}")
        for lane in range(lanes):
            index = group * lanes + lane
            raw = int(word[(lanes - 1 - lane) * 8:(lanes - lane) * 8], 16)
            if raw >= 1 << 31:
                raw -= 1 << 32
            if index < length:
                values[index] = raw
    return values


@dataclass(frozen=True)
class LeNetInt8Weights:
    c1_w: list[list[int]]
    c1_b: list[int]
    c2_w: list[list[int]]
    c2_b: list[int]
    c3_w: list[list[int]]
    c3_b: list[int]
    fc1_w: list[list[int]]
    fc1_b: list[int]
    fc2_w: list[list[int]]
    fc2_b: list[int]


def load_int8_weights(mem_dir: Path) -> LeNetInt8Weights:
    def weight(name: str, rows: int, cols: int) -> list[list[int]]:
        return load_packed_matrix(mem_dir / f"tb_{name}_weights.hex", rows, cols)

    def bias(name: str, length: int) -> list[int]:
        return load_packed_bias(mem_dir / f"tb_{name}_bias.hex", length)

    return LeNetInt8Weights(
        weight("c1", 25, 6), bias("c1", 6),
        weight("c2", 150, 16), bias("c2", 16),
        weight("c3", 400, 120), bias("c3", 120),
        weight("fc1", 120, 84), bias("fc1", 84),
        weight("fc2", 84, 10), bias("fc2", 10),
    )


def int8_conv(
    values: list[int],
    height: int,
    width: int,
    input_channels: int,
    output_channels: int,
    kernel: int,
    weights: list[list[int]],
    biases: list[int],
) -> tuple[list[int], int, int]:
    output_height = height - kernel + 1
    output_width = width - kernel + 1
    output = [0] * (output_height * output_width * output_channels)
    for oy in range(output_height):
        for ox in range(output_width):
            for oc in range(output_channels):
                acc = signed_wrap(biases[oc], 32)
                for ky in range(kernel):
                    for kx in range(kernel):
                        for ic in range(input_channels):
                            input_index = ((oy + ky) * width + ox + kx) * input_channels + ic
                            weight_index = (ky * kernel + kx) * input_channels + ic
                            product = signed_wrap(values[input_index], 8) * signed_wrap(weights[weight_index][oc], 8)
                            acc = signed_wrap(acc + product, 32)
                output_index = (oy * output_width + ox) * output_channels + oc
                output[output_index] = saturate_int8(max(0, requantize_int8(acc)))
    return output, output_height, output_width


def int8_pool(values: list[int], height: int, width: int, channels: int) -> tuple[list[int], int, int]:
    output_height, output_width = height // 2, width // 2
    output = [0] * (output_height * output_width * channels)
    for oy in range(output_height):
        for ox in range(output_width):
            for channel in range(channels):
                output[(oy * output_width + ox) * channels + channel] = max(
                    values[((oy * 2 + dy) * width + ox * 2 + dx) * channels + channel]
                    for dy in range(2) for dx in range(2)
                )
    return output, output_height, output_width


def int8_linear(
    values: list[int],
    output_size: int,
    weights: list[list[int]],
    biases: list[int],
    relu: bool,
) -> list[int]:
    output = []
    for out_index in range(output_size):
        acc = signed_wrap(biases[out_index], 32)
        for input_index, value in enumerate(values):
            product = signed_wrap(value, 8) * signed_wrap(weights[input_index][out_index], 8)
            acc = signed_wrap(acc + product, 32)
        value = requantize_int8(acc)
        output.append(max(0, value) if relu else acc)
    return output


def int8_lenet(image: Tensor, weights: LeNetInt8Weights) -> tuple[int, list[int]]:
    """Run the active RTL LeNet datapath using explicit integer arithmetic."""
    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]
    quantized = torch.floor(image * QUANT_LEVELS + 0.5).to(torch.int64)
    padded = torch.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=torch.int64)
    padded[2:30, 2:30] = quantized
    values = padded.flatten().tolist()

    values, height, width = int8_conv(values, 32, 32, 1, 6, 5, weights.c1_w, weights.c1_b)
    values, height, width = int8_pool(values, height, width, 6)
    values, height, width = int8_conv(values, height, width, 6, 16, 5, weights.c2_w, weights.c2_b)
    values, height, width = int8_pool(values, height, width, 16)
    values, height, width = int8_conv(values, height, width, 16, 120, 5, weights.c3_w, weights.c3_b)
    values = int8_linear(values, 84, weights.fc1_w, weights.fc1_b, relu=True)
    logits = int8_linear(values, 10, weights.fc2_w, weights.fc2_b, relu=False)
    return max(range(NUM_CLASSES), key=logits.__getitem__), logits


def load_fp32_checkpoint(path: Path, device: torch.device) -> LeNetFP32:
    """Load common PyTorch checkpoint layouts into the matching LeNet model."""
    checkpoint: Any = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, nn.Module):
        model = checkpoint
        if not isinstance(model, LeNetFP32):
            raise TypeError(
                f"checkpoint contains {type(model).__name__}, not the expected LeNet topology"
            )
    else:
        if not isinstance(checkpoint, dict):
            raise TypeError("checkpoint must be a torch module or a state-dict dictionary")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
        if not isinstance(state_dict, dict):
            raise TypeError("checkpoint does not contain a valid state_dict")
        cleaned = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state_dict.items()
        }
        model = LeNetFP32()
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"checkpoint keys do not match LeNet: missing={list(missing)}, "
                f"unexpected={list(unexpected)}"
            )

    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def _parse_int(value: str, field: str, row_number: int) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(
            f"invalid integer in column '{field}' on INT8 row {row_number}: {value!r}"
        ) from exc


def read_int8_results(path: Path) -> dict[int, Int8Result]:
    """Read indexed HDL results and validate optional logits/predictions."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        fields = set(reader.fieldnames)
        required = {"index", "prediction"}
        missing = required - fields
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

        logit_fields = [f"logit_{i}" for i in range(NUM_CLASSES)]
        has_all_logits = set(logit_fields).issubset(fields)
        has_some_logits = any(name in fields for name in logit_fields)
        if has_some_logits and not has_all_logits:
            raise ValueError(
                f"{path} must contain all ten logit columns or none of them"
            )

        results: dict[int, Int8Result] = {}
        for row_number, row in enumerate(reader, start=2):
            index = _parse_int(row["index"], "index", row_number)
            prediction = _parse_int(row["prediction"], "prediction", row_number)
            if not 0 <= prediction < NUM_CLASSES:
                raise ValueError(f"prediction out of range on INT8 row {row_number}")
            if index in results:
                raise ValueError(f"duplicate INT8 sample index {index}")

            label = None
            if row.get("label", "") != "":
                label = _parse_int(row["label"], "label", row_number)
                if not 0 <= label < NUM_CLASSES:
                    raise ValueError(f"label out of range on INT8 row {row_number}")

            logits = None
            if has_all_logits:
                parsed_logits = tuple(
                    _parse_int(row[name], name, row_number) for name in logit_fields
                )
                argmax_prediction = max(range(NUM_CLASSES), key=parsed_logits.__getitem__)
                if prediction != argmax_prediction:
                    raise ValueError(
                        f"INT8 prediction mismatch on row {row_number}: "
                        f"prediction={prediction}, argmax(logits)={argmax_prediction}"
                    )
                logits = parsed_logits

            results[index] = Int8Result(index, prediction, label, logits)

    if not results:
        raise ValueError(f"{path} contains no INT8 results")
    return results


def make_confusion_matrix(labels: Iterable[int], predictions: Iterable[int]) -> list[list[int]]:
    matrix = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
    for label, prediction in zip(labels, predictions):
        matrix[label][prediction] += 1
    return matrix


def write_matrix(path: Path, matrix: list[list[int]], row_name: str, col_name: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([row_name] + list(range(NUM_CLASSES)))
        for row_index, row in enumerate(matrix):
            writer.writerow([row_index] + row)


def accuracy(predictions: Tensor, labels: Tensor) -> float:
    return float((predictions == labels).float().mean().item())


def evaluate_fp32(
    model: nn.Module,
    dataset: Subset,
    indices: list[int],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[int, int], dict[int, int]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions: dict[int, int] = {}
    labels: dict[int, int] = {}
    position = 0
    with torch.inference_mode():
        for images, batch_labels in loader:
            inputs = torch.stack([quantize_and_pad(image) for image in images]).to(device)
            batch_predictions = model(inputs).argmax(dim=1).cpu().tolist()
            for offset, prediction in enumerate(batch_predictions):
                sample_index = indices[position + offset]
                predictions[sample_index] = int(prediction)
                labels[sample_index] = int(batch_labels[offset])
            position += len(batch_predictions)
    return predictions, labels


def evaluate_int8(
    dataset: Subset,
    indices: list[int],
    weights: LeNetInt8Weights,
) -> tuple[dict[int, int], dict[int, list[int]]]:
    predictions: dict[int, int] = {}
    logits_by_index: dict[int, list[int]] = {}
    for position, sample in enumerate(dataset):
        image, _ = sample
        prediction, logits = int8_lenet(image, weights)
        index = indices[position]
        predictions[index] = prediction
        logits_by_index[index] = logits
    return predictions, logits_by_index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare FP32 LeNet and INT8/HDL predictions using MNIST."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mnist-root", type=Path, required=True)
    parser.add_argument(
        "--int8-mem-dir",
        type=Path,
        default=Path("mem"),
        help="directory containing tb_*_weights.hex and tb_*_bias.hex",
    )
    parser.add_argument(
        "--int8-results",
        type=Path,
        help="optional HDL CSV; if supplied, compare it with Python INT8 results",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means the complete MNIST test set")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be non-negative")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested but CUDA is unavailable")

    try:
        from torchvision.datasets import MNIST
        from torchvision.transforms import ToTensor
    except ImportError as exc:
        raise SystemExit(
            "torchvision is required for MNIST evaluation; install a version "
            "compatible with the selected PyTorch environment"
        ) from exc

    device = torch.device(args.device)
    dataset = MNIST(args.mnist_root, train=False, transform=ToTensor(), download=args.download)

    hdl_results = read_int8_results(args.int8_results) if args.int8_results else None
    available_indices = list(range(len(dataset))) if hdl_results is None else sorted(hdl_results)
    if args.limit:
        available_indices = available_indices[: args.limit]
    if not available_indices:
        raise ValueError("no samples selected")
    if available_indices[-1] >= len(dataset):
        raise ValueError(
            f"INT8 result index {available_indices[-1]} exceeds MNIST test set size {len(dataset)}"
        )

    selected_dataset = Subset(dataset, available_indices)
    model = load_fp32_checkpoint(args.checkpoint, device)
    int8_weights = load_int8_weights(args.int8_mem_dir)
    fp32_predictions, labels = evaluate_fp32(
        model, selected_dataset, available_indices, device, args.batch_size
    )
    python_int8_predictions, int8_logits = evaluate_int8(
        selected_dataset, available_indices, int8_weights
    )

    if hdl_results is not None:
        selected_results = {index: hdl_results[index] for index in available_indices}
        for index, result in selected_results.items():
            if result.prediction != python_int8_predictions[index]:
                raise ValueError(
                    f"HDL/Python INT8 prediction mismatch at sample {index}: "
                    f"HDL={result.prediction}, Python={python_int8_predictions[index]}"
                )
            if result.label is not None and result.label != labels[index]:
                raise ValueError(
                    f"label mismatch at sample {index}: HDL file={result.label}, "
                    f"MNIST={labels[index]}"
                )
        int8_predictions = {index: selected_results[index].prediction for index in available_indices}
    else:
        int8_predictions = python_int8_predictions

    label_tensor = torch.tensor([labels[index] for index in available_indices])
    fp32_tensor = torch.tensor([fp32_predictions[index] for index in available_indices])
    int8_tensor = torch.tensor([int8_predictions[index] for index in available_indices])

    fp32_accuracy = accuracy(fp32_tensor, label_tensor)
    int8_accuracy = accuracy(int8_tensor, label_tensor)
    fp32_correct = fp32_tensor == label_tensor
    int8_correct = int8_tensor == label_tensor
    disagreement = fp32_tensor != int8_tensor

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_matrix(
        output_dir / "fp32_confusion_matrix.csv",
        make_confusion_matrix(label_tensor.tolist(), fp32_tensor.tolist()),
        "true_class",
        "fp32_predicted_class",
    )
    write_matrix(
        output_dir / "int8_confusion_matrix.csv",
        make_confusion_matrix(label_tensor.tolist(), int8_tensor.tolist()),
        "true_class",
        "int8_predicted_class",
    )
    write_matrix(
        output_dir / "fp32_vs_int8_confusion_matrix.csv",
        make_confusion_matrix(fp32_tensor.tolist(), int8_tensor.tolist()),
        "fp32_predicted_class",
        "int8_predicted_class",
    )

    with (output_dir / "per_sample_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "index",
                "label",
                "fp32_prediction",
                "python_int8_prediction",
                "reported_int8_prediction",
                "fp32_correct",
                "int8_correct",
            ]
        )
        for offset, index in enumerate(available_indices):
            writer.writerow(
                [
                    index,
                    label_tensor[offset].item(),
                    fp32_tensor[offset].item(),
                    python_int8_predictions[index],
                    int8_tensor[offset].item(),
                    int(fp32_correct[offset].item()),
                    int(int8_correct[offset].item()),
                ]
            )

    metrics = {
        "samples": len(available_indices),
        "fp32_accuracy": fp32_accuracy,
        "int8_accuracy": int8_accuracy,
        "accuracy_loss_int8_minus_fp32": int8_accuracy - fp32_accuracy,
        "accuracy_loss_percentage_points": (int8_accuracy - fp32_accuracy) * 100.0,
        "prediction_disagreement_count": int(disagreement.sum().item()),
        "prediction_disagreement_rate": float(disagreement.float().mean().item()),
        "both_correct_count": int((fp32_correct & int8_correct).sum().item()),
        "fp32_only_correct_count": int((fp32_correct & ~int8_correct).sum().item()),
        "int8_only_correct_count": int((~fp32_correct & int8_correct).sum().item()),
        "both_wrong_count": int((~fp32_correct & ~int8_correct).sum().item()),
        "checkpoint": str(args.checkpoint),
        "int8_mem_dir": str(args.int8_mem_dir),
        "int8_results": str(args.int8_results) if args.int8_results else None,
        "input_preprocessing": "MNIST 28x28 -> round_half_up(pixel*15/255) -> center-pad 32x32 -> divide by 15 for FP32",
        "int8_arithmetic": "signed INT8 weights/activations, INT32 wrapped accumulation, post_proc round-half-up and INT8 saturation, max-pool, greedy argmax",
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
