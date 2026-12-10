"""Assistant-only bf16 LoRA SFT trainer for Study 4 domain-adapted edge LLM on RTX A6000.

Trains strictly on assistant JSON command completions (prompt tokens masked with -100)
using PEFT LoRA (r=32, alpha=64) across all attention + MLP projections, then merges
the LoRA weights into a standalone HuggingFace checkpoint ready for 4-bit MLX conversion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model


class FlushLogCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            print(f"[step {state.global_step}/{state.max_steps}] {json.dumps(logs)}", flush=True)


class AssistantOnlyChatDataset(Dataset):
    """Tokenizes chat examples with exact prompt masking (-100) on system+user turns."""

    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 4608, disable_thinking: bool = False):
        self.samples: list[dict[str, list[int]]] = []
        self.dropped_too_long = 0
        raw_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        tpl_kwargs = {"enable_thinking": False} if disable_thinking else {}

        def render(msgs, add_gen: bool) -> str:
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, **tpl_kwargs)
            except TypeError:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)

        eos = tokenizer.eos_token or ""
        for row in raw_rows:
            msgs = row["messages"]
            assert len(msgs) >= 3 and msgs[-1]["role"] == "assistant"
            prompt_text = render(msgs[:-1], add_gen=True)
            full_text = render(msgs, add_gen=False)
            if eos and eos not in full_text[-len(eos)-4:]:
                full_text += eos

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

            if len(full_ids) > max_length:
                self.dropped_too_long += 1
                continue

            # Ensure exact prefix alignment
            prefix_len = len(prompt_ids)
            if full_ids[:prefix_len] != prompt_ids:
                # Fallback: locate longest common prefix
                prefix_len = 0
                for a, b in zip(prompt_ids, full_ids):
                    if a == b:
                        prefix_len += 1
                    else:
                        break
            if prefix_len >= len(full_ids):
                continue

            labels = [-100] * prefix_len + full_ids[prefix_len:]
            self.samples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for TensorCore throughput
        max_len = ((max_len + 7) // 8) * 8
        batch_ids, batch_labels, batch_mask = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad_n = max_len - n
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
            batch_mask.append([1] * n + [0] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--valid-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    print(f"[train] base={args.base_model} | epochs={args.epochs} lr={args.lr} r={args.lora_r}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = AssistantOnlyChatDataset(args.train_jsonl, tokenizer, args.max_length, args.disable_thinking)
    valid_ds = AssistantOnlyChatDataset(args.valid_jsonl, tokenizer, args.max_length, args.disable_thinking)
    max_tok_seen = max(len(x["input_ids"]) for x in train_ds.samples)
    avg_comp = sum(sum(1 for t in x["labels"] if t != -100) for x in train_ds.samples) / len(train_ds.samples)
    print(
        f"[data] train={len(train_ds)} (dropped>{args.max_length}: {train_ds.dropped_too_long}) | "
        f"valid={len(valid_ds)} | max_tok={max_tok_seen} | avg_completion_tok={avg_comp:.1f}",
        flush=True,
    )

    cfg = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True)
    is_vlm = getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen2_vl")
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    if is_vlm:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    else:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[FlushLogCallback()],
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    print(f"[done] train_loss={train_result.training_loss:.4f} | eval_loss={eval_metrics['eval_loss']:.4f} | wall={time.monotonic()-t0:.1f}s", flush=True)

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(args.merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.merged_dir)
    base_dir = Path(args.base_model)
    if base_dir.is_dir():
        for extra in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
            src = base_dir / extra
            if src.exists() and not (args.merged_dir / extra).exists():
                shutil.copy2(src, args.merged_dir / extra)

    summary = {
        "base_model": args.base_model,
        "train_samples": len(train_ds),
        "valid_samples": len(valid_ds),
        "max_tok_seen": max_tok_seen,
        "avg_completion_tok": round(avg_comp, 2),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_loss": float(train_result.training_loss),
        "eval_loss": float(eval_metrics["eval_loss"]),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (args.merged_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] merged model -> {args.merged_dir}", flush=True)


if __name__ == "__main__":
    main()
