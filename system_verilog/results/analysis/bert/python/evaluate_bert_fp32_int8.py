#!/usr/bin/env python3
"""Evaluate the trained hardware-aligned BERT in FP32 and exported INT8."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    source_dir = Path(__file__).resolve().parents[4] / "python" / "weight_gen"
    sys.path.insert(0, str(source_dir))
    import train_bert as reference

    device = torch.device("cpu")
    checkpoint = args.run_dir / "best_sst2_model.pt"
    quantized_path = args.run_dir / "bert_int8_quantized.pt"
    vocab_path = args.run_dir / "vocab.json"
    train_tsv = reference.download_sst2(str(args.data_dir))
    dev_tsv = Path(train_tsv).parent / "dev.tsv"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    dataset = reference.SST2Dataset(
        str(dev_tsv), vocab, max_len=args.seq_len, vocab_size=args.vocab_size
    )
    model = reference.HardwareAlignedTransformer(
        vocab_size=args.vocab_size,
        d_model=64,
        num_heads=4,
        d_ff=256,
        num_layers=2,
        seq_len=args.seq_len,
    )
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    quant = torch.load(quantized_path, map_location="cpu", weights_only=False)

    labels: list[int] = []
    fp32_predictions: list[int] = []
    int8_predictions: list[int] = []
    with torch.inference_mode():
        for index in range(len(dataset) if not args.limit else min(args.limit, len(dataset))):
            token_ids, label = dataset[index]
            logits, _ = model(token_ids.unsqueeze(0))
            fp32_prediction = int(logits.argmax(dim=-1).item())
            tokens = token_ids.tolist()
            embedded = []
            for position, token in enumerate(tokens):
                summed = [
                    reference.clamp8(
                        quant["token_embed"][token][column]
                        + quant["pos_embed"][position][column]
                    )
                    for column in range(64)
                ]
                embedded.append(
                    reference.layernorm_row(
                        summed,
                        quant["embed_ln_gamma"],
                        quant["embed_ln_beta"],
                        epsilon=1,
                        mult=1,
                        shift=8,
                    )
                )
            layer0 = reference.compute_encoder_golden(
                embedded,
                quant["Wq_layers"][0],
                quant["Wk_layers"][0],
                quant["Wv_layers"][0],
                quant["Wo_layers"][0],
                quant["ln1_gamma_layers"][0],
                quant["ln1_beta_layers"][0],
                quant["W1_layers"][0],
                quant["b1_layers"][0],
                quant["W2_layers"][0],
                quant["b2_layers"][0],
                quant["ln2_gamma_layers"][0],
                quant["ln2_beta_layers"][0],
                proj_mult=35,
                proj_shift=14,
                scale_shift=7,
                wo_mult=35,
                wo_shift=14,
                ln1_shift=8,
                fc1_mult=39,
                fc1_shift=14,
                fc2_mult=35,
                fc2_shift=14,
                ln2_shift=8,
            )
            layer1 = reference.compute_encoder_golden(
                layer0,
                quant["Wq_layers"][1],
                quant["Wk_layers"][1],
                quant["Wv_layers"][1],
                quant["Wo_layers"][1],
                quant["ln1_gamma_layers"][1],
                quant["ln1_beta_layers"][1],
                quant["W1_layers"][1],
                quant["b1_layers"][1],
                quant["W2_layers"][1],
                quant["b2_layers"][1],
                quant["ln2_gamma_layers"][1],
                quant["ln2_beta_layers"][1],
                proj_mult=35,
                proj_shift=14,
                scale_shift=7,
                wo_mult=35,
                wo_shift=14,
                ln1_shift=8,
                fc1_mult=39,
                fc1_shift=14,
                fc2_mult=35,
                fc2_shift=14,
                ln2_shift=8,
            )
            cls = layer1[0]
            classifier = quant["classifier_weight"]
            bias = quant["classifier_bias"]
            int8_logits = [
                sum(cls[column] * classifier[column][out] for column in range(64))
                + bias[out]
                for out in range(2)
            ]
            labels.append(int(label))
            fp32_predictions.append(fp32_prediction)
            int8_predictions.append(int(max(range(2), key=int8_logits.__getitem__)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, predictions in (
        ("fp32", fp32_predictions),
        ("int8", int8_predictions),
    ):
        matrix = [[0, 0], [0, 0]]
        for label, prediction in zip(labels, predictions):
            matrix[label][prediction] += 1
        with (args.output_dir / f"{name}_confusion_matrix.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["true_class", 0, 1])
            for row, values in enumerate(matrix):
                writer.writerow([row] + values)

    fp32_correct = sum(a == b for a, b in zip(labels, fp32_predictions))
    int8_correct = sum(a == b for a, b in zip(labels, int8_predictions))
    metrics = {
        "samples": len(labels),
        "fp32_accuracy": fp32_correct / len(labels),
        "int8_accuracy": int8_correct / len(labels),
        "accuracy_loss_percentage_points": (int8_correct - fp32_correct) / len(labels) * 100,
        "prediction_disagreement_count": sum(
            a != b for a, b in zip(fp32_predictions, int8_predictions)
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
