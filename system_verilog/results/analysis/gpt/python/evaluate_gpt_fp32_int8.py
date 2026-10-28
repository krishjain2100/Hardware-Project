#!/usr/bin/env python3
"""Compare hardware-aligned TinyStories GPT FP32 and Python INT8 inference."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--vocab-file", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.limit <= 0 or args.batch_size <= 0:
        parser.error("--limit and --batch-size must be positive")

    source_dir = Path(__file__).resolve().parents[4] / "python"
    sys.path.insert(0, str(source_dir))
    import train_tinystories as reference

    raw_text = args.data_file.read_text(encoding="utf-8")
    tokenizer = reference.TinyStoriesTokenizer(vocab_size=512)
    tokenizer.load(str(args.vocab_file))
    tokens = tokenizer.encode(raw_text)
    dataset = reference.StoryDataset(tokens, seq_len=32)
    checkpoint = torch.load(
        args.run_dir / "tinystories_fp32.pt", map_location="cpu", weights_only=True
    )
    model = reference.TinyStoriesGPT(
        vocab_size=512, seq_len=32, d_model=64, num_heads=4, d_ff=256, num_layers=2
    )
    model.load_state_dict(checkpoint)
    model.eval()
    quant_data = torch.load(
        args.run_dir / "tinystories_int8.pt", map_location="cpu", weights_only=False
    )

    count = min(args.limit, len(dataset))
    total_tokens = 0
    fp32_correct = 0
    int8_correct = 0
    disagreements = 0
    fp32_nll = 0.0
    int8_nll = 0.0
    with torch.inference_mode():
        for index in range(count):
            input_ids, target_ids = dataset[index]
            fp32_logits = model(input_ids.unsqueeze(0))[0]
            fp32_log_probs = F.log_softmax(fp32_logits, dim=-1)
            fp32_predictions = fp32_logits.argmax(dim=-1).tolist()

            input_tokens = input_ids.tolist()
            quantized_input = []
            for position, token in enumerate(input_tokens):
                summed = [
                    reference.clamp8(
                        quant_data["token_embed"][token][column]
                        + quant_data["pos_embed"][position][column]
                    )
                    for column in range(64)
                ]
                quantized_input.append(
                    reference.layernorm_row(
                        summed,
                        quant_data["gamma"],
                        quant_data["beta"],
                        epsilon=1,
                        mult=1,
                        shift=4,
                    )
                )

            layer0 = reference.compute_decoder_layer_golden(
                quantized_input,
                quant_data["Wq_layers"][0],
                quant_data["Wk_layers"][0],
                quant_data["Wv_layers"][0],
                quant_data["Wo_layers"][0],
                quant_data["gamma"],
                quant_data["beta"],
                quant_data["W1_layers"][0],
                quant_data["b1_layers"][0],
                quant_data["W2_layers"][0],
                quant_data["b2_layers"][0],
                quant_data["gamma"],
                quant_data["beta"],
            )
            layer1 = reference.compute_decoder_layer_golden(
                layer0,
                quant_data["Wq_layers"][1],
                quant_data["Wk_layers"][1],
                quant_data["Wv_layers"][1],
                quant_data["Wo_layers"][1],
                quant_data["gamma"],
                quant_data["beta"],
                quant_data["W1_layers"][1],
                quant_data["b1_layers"][1],
                quant_data["W2_layers"][1],
                quant_data["b2_layers"][1],
                quant_data["gamma"],
                quant_data["beta"],
            )
            int8_logits = torch.tensor(
                [
                    [
                        sum(
                            layer1[position][column]
                            * quant_data["W_lm"][column][vocabulary]
                            for column in range(64)
                        )
                        + quant_data["b_lm"][vocabulary]
                        for vocabulary in range(512)
                    ]
                    for position in range(32)
                ],
                dtype=torch.float32,
            )
            int8_log_probs = F.log_softmax(int8_logits, dim=-1)
            targets = target_ids.tolist()
            int8_predictions = int8_logits.argmax(dim=-1).tolist()
            for position, target in enumerate(targets):
                fp32_correct += int(fp32_predictions[position] == target)
                int8_correct += int(int8_predictions[position] == target)
                disagreements += int(fp32_predictions[position] != int8_predictions[position])
                fp32_nll -= float(fp32_log_probs[position, target])
                int8_nll -= float(int8_log_probs[position, target])
                total_tokens += 1

    fp32_cross_entropy = fp32_nll / total_tokens
    int8_cross_entropy = int8_nll / total_tokens
    metrics = {
        "sequences": count,
        "tokens": total_tokens,
        "fp32_next_token_accuracy": fp32_correct / total_tokens,
        "int8_next_token_accuracy": int8_correct / total_tokens,
        "accuracy_loss_percentage_points": (int8_correct - fp32_correct) / total_tokens * 100,
        "prediction_disagreement_count": disagreements,
        "fp32_cross_entropy": fp32_cross_entropy,
        "int8_cross_entropy": int8_cross_entropy,
        "fp32_perplexity": math.exp(fp32_cross_entropy),
        "int8_perplexity": (
            math.exp(int8_cross_entropy) if int8_cross_entropy < 700 else float("inf")
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
