# %% [markdown]
# # On-Device PII Redactor — LayoutLMv3 Fine-Tuning & INT8 ONNX Export (Google Colab)
#
# Run in Google Colab with GPU enabled (Runtime -> Change runtime type -> T4 / L4 GPU).
# Install dependencies in the first Colab cell:
# ```bash
# !pip install -q "transformers>=4.44" "datasets>=3.0" "accelerate>=0.34" \
#   "seqeval>=1.2" "onnx>=1.16" "onnxscript>=0.1" "onnxruntime>=1.19" \
#   "pillow>=10.0" "matplotlib>=3.8"
# ```
# After running, download `pii_ner_onnx.zip` and extract into `models/pii_ner_onnx/` locally.

# %%
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.generate_layout_corpus import (  # noqa: E402
    ID2LABEL,
    LABEL2ID,
    generate_corpus,
)
from training.hf_dataset_adapter import (  # noqa: E402
    adapt_visual_hf_record,
    render_text_spans_to_layout_sample,
)

# %%
BASE_MODEL_ID = "microsoft/layoutlmv3-base"
IMAGE_SIZE = 224
IMAGE_MEAN = [0.5, 0.5, 0.5]
IMAGE_STD = [0.5, 0.5, 0.5]
MAX_SEQ_LENGTH = 512
ONNX_OPSET = 17


def _load_synthetic_split(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    base_dir = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            img_path = base_dir / row["image_path"]
            records.append(
                {
                    "image": Image.open(img_path).convert("RGB"),
                    "words": row["words"],
                    "bboxes": row["bboxes"],
                    "ner_tags": row["ner_tags"],
                    "source": f"synthetic_{row['split']}",
                }
            )
    return records


def _load_ai4privacy_renders(
    max_train: int,
    max_val: int,
    seed: int = 123,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    rng = random.Random(seed)
    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []
    needed_total = max_train + max_val
    if needed_total <= 0:
        return train_samples, val_samples

    print(f"Streaming up to {needed_total} records from ai4privacy/pii-masking-300k...")
    ds = load_dataset("ai4privacy/pii-masking-300k", split="train", streaming=True)
    for row in ds:
        if len(train_samples) >= max_train and len(val_samples) >= max_val:
            break
        text = str(row.get("source_text") or row.get("unmasked_text") or "")
        mask = row.get("privacy_mask") or []
        if not text or not mask:
            continue
        rendered = render_text_spans_to_layout_sample(text, mask, rng=rng)
        if rendered is None:
            continue
        if len(train_samples) < max_train:
            train_samples.append(rendered)
        elif len(val_samples) < max_val:
            val_samples.append(rendered)

    print(
        f"Adapted ai4privacy UI renders -> train={len(train_samples)}, val={len(val_samples)}"
    )
    return train_samples, val_samples


def _load_optional_visual_hf(dataset_id: str, max_rows: int) -> list[dict[str, Any]]:
    """Defensively load pre-boxed visual HF dataset rows when schema is compatible."""
    if max_rows <= 0:
        return []
    from datasets import load_dataset  # type: ignore[import-not-found]

    samples: list[dict[str, Any]] = []
    try:
        ds = load_dataset(dataset_id, split="train", streaming=True)
        for idx, row in enumerate(ds):
            if idx >= max_rows * 3 or len(samples) >= max_rows:
                break
            adapted = adapt_visual_hf_record(row, source_name=dataset_id)
            if adapted is not None:
                samples.append(adapted)
    except Exception as exc:  # pragma: no cover - network/HF schema guard in Colab
        print(f"[WARN] Skipping optional visual dataset {dataset_id}: {exc}")
    print(f"Adapted {len(samples)} records from {dataset_id}")
    return samples


def _build_torch_dataset(samples: list[dict[str, Any]], processor: Any) -> Any:
    """Encode samples lazily on __getitem__ to keep Colab RAM usage lean."""
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import Dataset  # type: ignore[import-not-found]

    class _LayoutDataset(Dataset):  # type: ignore[misc]
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = self._items[idx]
            enc = processor(
                images=item["image"],
                text=item["words"],
                boxes=item["bboxes"],
                word_labels=item["ner_tags"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                padding="max_length",
                return_tensors="pt",
            )
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "bbox": enc["bbox"].squeeze(0),
                "pixel_values": enc["pixel_values"].squeeze(0).to(torch.float32),
                "labels": enc["labels"].squeeze(0),
            }

    return _LayoutDataset(samples)


def _compute_seqeval_report(predictions: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    from seqeval.metrics import (  # type: ignore[import-not-found]
        classification_report,
        f1_score,
        precision_score,
        recall_score,
    )

    pred_ids = np.argmax(predictions, axis=-1)
    true_seqs: list[list[str]] = []
    pred_seqs: list[list[str]] = []

    for pred_row, label_row in zip(pred_ids, labels, strict=True):
        t_seq: list[str] = []
        p_seq: list[str] = []
        for p_id, l_id in zip(pred_row, label_row, strict=True):
            if int(l_id) == -100:
                continue
            t_seq.append(ID2LABEL[int(l_id)])
            p_seq.append(ID2LABEL[int(p_id)])
        true_seqs.append(t_seq)
        pred_seqs.append(p_seq)

    report = classification_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)
    per_entity: dict[str, dict[str, float]] = {}
    for key in ("PERSON", "ADDRESS", "ORG", "SECRET"):
        if key in report:
            per_entity[key] = {
                "precision": round(float(report[key]["precision"]), 4),
                "recall": round(float(report[key]["recall"]), 4),
                "f1": round(float(report[key]["f1-score"]), 4),
                "support": int(report[key]["support"]),
            }

    return {
        "precision": round(float(precision_score(true_seqs, pred_seqs, zero_division=0)), 4),
        "recall": round(float(recall_score(true_seqs, pred_seqs, zero_division=0)), 4),
        "f1": round(float(f1_score(true_seqs, pred_seqs, zero_division=0)), 4),
        "per_entity": per_entity,
    }


def _export_and_quantize_onnx(
    model: Any,
    processor: Any,
    sample_ds: Any,
    output_dir: Path,
) -> tuple[Path, dict[str, float]]:
    import onnxruntime as ort
    import torch  # type: ignore[import-not-found]
    from onnxruntime.quantization import (  # type: ignore[import-not-found]
        QuantType,
        quantize_dynamic,
    )

    class _OnnxExportWrapper(torch.nn.Module):  # type: ignore[misc]
        """Explicitly binds LayoutLMv3 keyword arguments for ONNX export."""

        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any,
            bbox: Any,
            pixel_values: Any,
        ) -> Any:
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                bbox=bbox,
                pixel_values=pixel_values,
            ).logits

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "model.fp32.onnx"
    int8_path = output_dir / "model.int8.onnx"

    cpu_model = model.to("cpu").eval()
    wrapper = _OnnxExportWrapper(cpu_model).eval()

    n_parity = min(5, len(sample_ds))
    batch_items = [sample_ds[i] for i in range(n_parity)]
    pt_ids = torch.stack([b["input_ids"] for b in batch_items])
    pt_mask = torch.stack([b["attention_mask"] for b in batch_items])
    pt_bbox = torch.stack([b["bbox"] for b in batch_items])
    pt_pixels = torch.stack([b["pixel_values"] for b in batch_items])
    pt_labels = torch.stack([b["labels"] for b in batch_items]).numpy()

    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask", "bbox", "pixel_values"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "bbox": {0: "batch", 1: "seq"},
            "pixel_values": {0: "batch"},
            "logits": {0: "batch", 1: "seq"},
        },
        "opset_version": ONNX_OPSET,
    }
    with torch.no_grad():
        try:
            torch.onnx.export(
                wrapper,
                (pt_ids[:1], pt_mask[:1], pt_bbox[:1], pt_pixels[:1]),
                str(fp32_path),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                wrapper,
                (pt_ids[:1], pt_mask[:1], pt_bbox[:1], pt_pixels[:1]),
                str(fp32_path),
                **export_kwargs,
            )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
        use_external_data_format=False,
    )

    # Measure total FP32 size (including any sidecar .data file), then clean up before check.
    fp32_files = list(output_dir.glob("model.fp32*"))
    fp32_mb = sum(p.stat().st_size for p in fp32_files) / (1024 * 1024)
    for fp32_artifact in fp32_files:
        fp32_artifact.unlink(missing_ok=True)
    if int8_path.with_suffix(".onnx.data").is_file():
        raise RuntimeError("INT8 model unexpectedly emitted external .onnx.data weights.")

    # Parity check on up to 5 samples (L-FT2).
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_logits = wrapper(pt_ids, pt_mask, pt_bbox, pt_pixels).numpy()

    ort_logits = sess.run(
        ["logits"],
        {
            "input_ids": pt_ids.numpy().astype(np.int64),
            "attention_mask": pt_mask.numpy().astype(np.int64),
            "bbox": pt_bbox.numpy().astype(np.int64),
            "pixel_values": pt_pixels.numpy().astype(np.float32),
        },
    )[0]

    valid_mask = pt_labels != -100
    pt_preds = np.argmax(pt_logits, axis=-1)[valid_mask]
    ort_preds = np.argmax(ort_logits, axis=-1)[valid_mask]
    token_agreement = float(np.mean(pt_preds == ort_preds)) if pt_preds.size else 1.0
    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    # Save tokenizer.json + preprocessing config without requiring transformers at runtime (L-FT3).
    processor.tokenizer.save_pretrained(str(output_dir))
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    label_cfg = {
        "base_model": BASE_MODEL_ID,
        "onnx_opset": ONNX_OPSET,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "label2id": LABEL2ID,
        "max_length": MAX_SEQ_LENGTH,
        "image_size": IMAGE_SIZE,
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
    }
    (output_dir / "label_map.json").write_text(json.dumps(label_cfg, indent=2), encoding="utf-8")

    return int8_path, {
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "size_reduction_ratio": round(fp32_mb / max(0.01, int8_mb), 2),
        "int8_token_parity": round(token_agreement, 4),
        "max_logit_abs_diff": round(max_logit_diff, 4),
    }


def _evaluate_onnx_holdout(int8_path: Path, holdout_ds: Any) -> tuple[dict[str, Any], float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    batch_size = 8
    total = len(holdout_ds)
    t0 = time.perf_counter()
    for start in range(0, total, batch_size):
        items = [holdout_ds[i] for i in range(start, min(total, start + batch_size))]
        logits = sess.run(
            ["logits"],
            {
                "input_ids": np.stack([it["input_ids"].numpy() for it in items]).astype(np.int64),
                "attention_mask": np.stack([it["attention_mask"].numpy() for it in items]).astype(
                    np.int64
                ),
                "bbox": np.stack([it["bbox"].numpy() for it in items]).astype(np.int64),
                "pixel_values": np.stack([it["pixel_values"].numpy() for it in items]).astype(
                    np.float32
                ),
            },
        )[0]
        all_logits.append(logits)
        all_labels.append(np.stack([it["labels"].numpy() for it in items]).astype(np.int64))
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, total)

    return (
        _compute_seqeval_report(
            np.concatenate(all_logits, axis=0),
            np.concatenate(all_labels, axis=0),
        ),
        round(elapsed_ms, 2),
    )


def _save_presentation_plots(
    work_dir: Path,
    log_history: list[dict[str, Any]],
    baseline_report: dict[str, Any],
    int8_report: dict[str, Any],
) -> None:
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    # 1. Training loss & validation F1 curves.
    train_steps = [e["step"] for e in log_history if "loss" in e]
    train_loss = [e["loss"] for e in log_history if "loss" in e]
    eval_epochs = [e["epoch"] for e in log_history if "eval_f1" in e]
    eval_f1 = [e["eval_f1"] for e in log_history if "eval_f1" in e]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    if train_steps:
        ax1.plot(train_steps, train_loss, color="#2563eb", linewidth=2)
    ax1.set_title("Training Loss (LayoutLMv3)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)

    if eval_epochs:
        ax2.plot(eval_epochs, eval_f1, marker="o", color="#16a34a", linewidth=2)
    ax2.set_title("Validation Entity F1 per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("F1 Score")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(work_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    # 2. Before vs After per-entity F1 bar chart.
    categories = ["Overall", "PERSON", "ADDRESS", "ORG", "SECRET"]
    base_scores = [baseline_report["f1"]] + [
        baseline_report["per_entity"].get(c, {}).get("f1", 0.0) for c in categories[1:]
    ]
    ft_scores = [int8_report["f1"]] + [
        int8_report["per_entity"].get(c, {}).get("f1", 0.0) for c in categories[1:]
    ]

    x = np.arange(len(categories))
    width = 0.35
    fig2, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(
        x - width / 2, base_scores, width, label="Baseline (Pre-Trained Head)", color="#94a3b8"
    )
    b2 = ax.bar(x + width / 2, ft_scores, width, label="Fine-Tuned INT8 ONNX", color="#2563eb")
    ax.set_ylabel("F1 Score (Disjoint Holdout)")
    ax.set_title("LayoutLMv3 PII Detection: Before vs. After Fine-Tuning")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0.0, 1.12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=8)
    fig2.tight_layout()
    fig2.savefig(work_dir / "before_after_f1.png", dpi=160)
    plt.close(fig2)


def run_colab_pipeline(args: argparse.Namespace) -> None:
    import torch  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForTokenClassification,
        AutoProcessor,
        Trainer,
        TrainingArguments,
    )

    work_dir = Path(args.work_dir)
    corpus_dir = work_dir / "synthetic_layout"
    bundle_dir = work_dir / "pii_ner_onnx"

    manifests = generate_corpus(
        corpus_dir,
        train_count=args.syn_train,
        val_count=args.syn_val,
        holdout_count=args.syn_holdout,
        seed=args.seed,
    )

    train_records = _load_synthetic_split(manifests["train"])
    val_records = _load_synthetic_split(manifests["val"])
    holdout_records = _load_synthetic_split(manifests["test_holdout"])

    dataset_breakdown = {
        "synthetic_train": len(train_records),
        "synthetic_val": len(val_records),
        "synthetic_test_holdout": len(holdout_records),
        "hf_ai4privacy_train": 0,
        "hf_ai4privacy_val": 0,
        "hf_visual_train": 0,
        "hf_visual_val": 0,
    }

    if args.hf_ai4privacy_train > 0:
        hf_tr, hf_val = _load_ai4privacy_renders(
            max_train=args.hf_ai4privacy_train,
            max_val=args.hf_ai4privacy_val,
            seed=args.seed + 99,
        )
        train_records.extend(hf_tr)
        val_records.extend(hf_val)
        dataset_breakdown["hf_ai4privacy_train"] = len(hf_tr)
        dataset_breakdown["hf_ai4privacy_val"] = len(hf_val)

    if args.hf_visual_dataset and args.hf_visual_rows > 0:
        vis_records = _load_optional_visual_hf(args.hf_visual_dataset, args.hf_visual_rows)
        if vis_records:
            split_idx = max(1, int(0.85 * len(vis_records)))
            train_records.extend(vis_records[:split_idx])
            val_records.extend(vis_records[split_idx:])
            dataset_breakdown["hf_visual_train"] = split_idx
            dataset_breakdown["hf_visual_val"] = len(vis_records) - split_idx

    random.Random(args.seed).shuffle(train_records)
    print(
        f"Dataset sizes -> train={len(train_records)}, val={len(val_records)}, "
        f"holdout={len(holdout_records)}"
    )

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, apply_ocr=False)
    train_ds = _build_torch_dataset(train_records, processor)
    val_ds = _build_torch_dataset(val_records, processor)
    holdout_ds = _build_torch_dataset(holdout_records, processor)

    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    import inspect

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwargs: dict[str, Any] = (
        {"warmup_ratio": 0.1} if "warmup_ratio" in ta_params else {"warmup_steps": 0.1}
    )

    training_args = TrainingArguments(
        output_dir=str(work_dir / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        report_to="none",
        remove_unused_columns=False,
        **warmup_kwargs,
    )

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        rep = _compute_seqeval_report(logits, labels)
        return {
            "precision": rep["precision"],
            "recall": rep["recall"],
            "f1": rep["f1"],
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    # 1. Baseline (before fine-tuning) metrics on disjoint holdout.
    baseline_out = trainer.predict(holdout_ds)
    baseline_report = _compute_seqeval_report(baseline_out.predictions, baseline_out.label_ids)
    print(f"Baseline holdout (pre-finetune): {baseline_report}")

    # 2. Fine-tune on GPU.
    train_start = time.perf_counter()
    trainer.train()
    train_seconds = round(time.perf_counter() - train_start, 2)

    # 3. Fine-tuned PyTorch metrics on disjoint holdout.
    ft_out = trainer.predict(holdout_ds)
    finetuned_report = _compute_seqeval_report(ft_out.predictions, ft_out.label_ids)
    print(f"Fine-tuned holdout (PyTorch): {finetuned_report}")

    # 4. Export ONNX + INT8 quantize + parity check.
    int8_path, export_stats = _export_and_quantize_onnx(
        trainer.model,
        processor,
        holdout_ds,
        bundle_dir,
    )
    int8_report, int8_ms_per_img = _evaluate_onnx_holdout(int8_path, holdout_ds)
    print(f"Fine-tuned holdout (INT8 ONNX): {int8_report} ({int8_ms_per_img} ms/img)")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    metrics_payload = {
        "base_model": BASE_MODEL_ID,
        "hardware": gpu_name,
        "training_seconds": train_seconds,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "max_seq_length": MAX_SEQ_LENGTH,
            "fp16": torch.cuda.is_available(),
        },
        "dataset_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test_holdout": len(holdout_records),
            "breakdown": dataset_breakdown,
        },
        "baseline_holdout": baseline_report,
        "finetuned_pytorch_holdout": finetuned_report,
        "finetuned_int8_onnx_holdout": int8_report,
        "int8_eval_ms_per_image": int8_ms_per_img,
        "onnx_export": export_stats,
        "training_history": trainer.state.log_history,
    }
    metrics_text = json.dumps(metrics_payload, indent=2)
    (bundle_dir / "metrics.json").write_text(metrics_text, encoding="utf-8")
    (work_dir / "metrics.json").write_text(metrics_text, encoding="utf-8")

    _save_presentation_plots(work_dir, trainer.state.log_history, baseline_report, int8_report)

    zip_path = shutil.make_archive(str(work_dir / "pii_ner_onnx"), "zip", root_dir=bundle_dir)
    print(f"Saved drop-in bundle: {zip_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LayoutLMv3 PII NER in Colab.")
    parser.add_argument("--work-dir", default="colab_artifacts")
    parser.add_argument("--syn-train", type=int, default=1000)
    parser.add_argument("--syn-val", type=int, default=200)
    parser.add_argument("--syn-holdout", type=int, default=200)
    parser.add_argument("--hf-ai4privacy-train", type=int, default=1000)
    parser.add_argument("--hf-ai4privacy-val", type=int, default=150)
    parser.add_argument("--hf-visual-dataset", default="WebPII/webpii")
    parser.add_argument("--hf-visual-rows", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    run_colab_pipeline(parser.parse_args())


if __name__ == "__main__":
    main()
