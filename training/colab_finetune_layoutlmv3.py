# %% [markdown]
# # On-Device PII Redactor — LayoutLMv3 Fine-Tuning & INT8 ONNX Export (Google Colab)
#
# Run in Google Colab with GPU enabled (Runtime -> Change runtime type -> T4 / L4 GPU).
# Install dependencies in the first Colab cell:
# ```bash
# !pip install -q "transformers>=4.44" "datasets>=3.0" "accelerate>=0.34" \
#   "seqeval>=1.2" "onnx>=1.16" "onnxruntime>=1.19" "pillow>=10.0"
# ```
# After running, download `pii_ner_onnx.zip` and extract into `models/pii_ner_onnx/` locally.

# %%
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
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
        for row in ds:
            if len(samples) >= max_rows:
                break
            adapted = adapt_visual_hf_record(row, source_name=dataset_id)
            if adapted is not None:
                samples.append(adapted)
    except Exception as exc:  # pragma: no cover - network/HF schema guard in Colab
        print(f"[WARN] Skipping optional visual dataset {dataset_id}: {exc}")
    print(f"Adapted {len(samples)} records from {dataset_id}")
    return samples


def _encode_samples(samples: list[dict[str, Any]], processor: Any) -> Any:
    from datasets import Dataset  # type: ignore[import-not-found]

    images = [s["image"] for s in samples]
    words_list = [s["words"] for s in samples]
    boxes_list = [s["bboxes"] for s in samples]
    labels_list = [s["ner_tags"] for s in samples]

    encodings = processor(
        images=images,
        text=words_list,
        boxes=boxes_list,
        word_labels=labels_list,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
    )
    # Note: LayoutLMv3Processor returns pixel_values as list of numpy arrays.
    return Dataset.from_dict(
        {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "bbox": encodings["bbox"],
            "pixel_values": [np.asarray(pv, dtype=np.float32) for pv in encodings["pixel_values"]],
            "labels": encodings["labels"],
        }
    )


def _compute_seqeval_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    from seqeval.metrics import (  # type: ignore[import-not-found]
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

    return {
        "precision": float(precision_score(true_seqs, pred_seqs)),
        "recall": float(recall_score(true_seqs, pred_seqs)),
        "f1": float(f1_score(true_seqs, pred_seqs)),
    }


def _export_and_quantize_onnx(
    model: Any,
    processor: Any,
    sample_batch: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path, dict[str, float]]:
    import onnxruntime as ort
    import torch  # type: ignore[import-not-found]
    from onnxruntime.quantization import (  # type: ignore[import-not-found]
        QuantType,
        quantize_dynamic,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "model.fp32.onnx"
    int8_path = output_dir / "model.int8.onnx"

    cpu_model = model.to("cpu").eval()
    dummy_ids = torch.tensor(sample_batch["input_ids"][:1], dtype=torch.long)
    dummy_mask = torch.tensor(sample_batch["attention_mask"][:1], dtype=torch.long)
    dummy_bbox = torch.tensor(sample_batch["bbox"][:1], dtype=torch.long)
    dummy_pixels = torch.tensor(np.asarray(sample_batch["pixel_values"][:1]), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            cpu_model,
            (dummy_ids, dummy_mask, dummy_bbox, dummy_pixels),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "bbox", "pixel_values"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "bbox": {0: "batch", 1: "seq"},
                "pixel_values": {0: "batch"},
                "logits": {0: "batch", 1: "seq"},
            },
            opset_version=ONNX_OPSET,
        )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # Parity check on up to 5 samples (L-FT2).
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    n_parity = min(5, len(sample_batch["input_ids"]))
    pt_ids = torch.tensor(sample_batch["input_ids"][:n_parity], dtype=torch.long)
    pt_mask = torch.tensor(sample_batch["attention_mask"][:n_parity], dtype=torch.long)
    pt_bbox = torch.tensor(sample_batch["bbox"][:n_parity], dtype=torch.long)
    pt_pixels = torch.tensor(
        np.asarray(sample_batch["pixel_values"][:n_parity]), dtype=torch.float32
    )

    with torch.no_grad():
        pt_logits = cpu_model(
            input_ids=pt_ids,
            attention_mask=pt_mask,
            bbox=pt_bbox,
            pixel_values=pt_pixels,
        ).logits.numpy()

    ort_logits = sess.run(
        ["logits"],
        {
            "input_ids": np.asarray(sample_batch["input_ids"][:n_parity], dtype=np.int64),
            "attention_mask": np.asarray(sample_batch["attention_mask"][:n_parity], dtype=np.int64),
            "bbox": np.asarray(sample_batch["bbox"][:n_parity], dtype=np.int64),
            "pixel_values": np.asarray(sample_batch["pixel_values"][:n_parity], dtype=np.float32),
        },
    )[0]

    valid_mask = np.asarray(sample_batch["labels"][:n_parity]) != -100
    pt_preds = np.argmax(pt_logits, axis=-1)[valid_mask]
    ort_preds = np.argmax(ort_logits, axis=-1)[valid_mask]
    token_agreement = float(np.mean(pt_preds == ort_preds)) if pt_preds.size else 1.0
    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    # Save tokenizer.json + preprocessing config without requiring transformers at runtime (L-FT3).
    processor.tokenizer.save_pretrained(str(output_dir))
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    fp32_path.unlink(missing_ok=True)  # Keep bundle compact with INT8 weights only.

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

    return fp32_path, int8_path, {
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "int8_token_parity": round(token_agreement, 4),
        "max_logit_abs_diff": round(max_logit_diff, 4),
    }


def _evaluate_onnx_holdout(int8_path: Path, holdout_ds: Any) -> dict[str, float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    batch_size = 8
    total = len(holdout_ds)
    for start in range(0, total, batch_size):
        batch = holdout_ds[start : start + batch_size]
        logits = sess.run(
            ["logits"],
            {
                "input_ids": np.asarray(batch["input_ids"], dtype=np.int64),
                "attention_mask": np.asarray(batch["attention_mask"], dtype=np.int64),
                "bbox": np.asarray(batch["bbox"], dtype=np.int64),
                "pixel_values": np.asarray(batch["pixel_values"], dtype=np.float32),
            },
        )[0]
        all_logits.append(logits)
        all_labels.append(np.asarray(batch["labels"], dtype=np.int64))

    return _compute_seqeval_metrics(
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
    )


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

    if args.hf_ai4privacy_train > 0:
        hf_tr, hf_val = _load_ai4privacy_renders(
            max_train=args.hf_ai4privacy_train,
            max_val=args.hf_ai4privacy_val,
            seed=args.seed + 99,
        )
        train_records.extend(hf_tr)
        val_records.extend(hf_val)

    if args.hf_visual_dataset:
        vis_records = _load_optional_visual_hf(args.hf_visual_dataset, args.hf_visual_rows)
        if vis_records:
            split_idx = max(1, int(0.85 * len(vis_records)))
            train_records.extend(vis_records[:split_idx])
            val_records.extend(vis_records[split_idx:])

    random.Random(args.seed).shuffle(train_records)
    print(
        f"Dataset sizes -> train={len(train_records)}, val={len(val_records)}, "
        f"holdout={len(holdout_records)}"
    )

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, apply_ocr=False)
    train_ds = _encode_samples(train_records, processor)
    val_ds = _encode_samples(val_records, processor)
    holdout_ds = _encode_samples(holdout_records, processor)

    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=str(work_dir / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        report_to="none",
        remove_unused_columns=False,
    )

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        return _compute_seqeval_metrics(logits, labels)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    # 1. Baseline (before fine-tuning) metrics on disjoint holdout.
    baseline_out = trainer.predict(holdout_ds)
    baseline_metrics = _compute_seqeval_metrics(baseline_out.predictions, baseline_out.label_ids)
    print(f"Baseline holdout (pre-finetune): {baseline_metrics}")

    # 2. Fine-tune on GPU.
    trainer.train()

    # 3. Fine-tuned PyTorch metrics on disjoint holdout.
    ft_out = trainer.predict(holdout_ds)
    finetuned_metrics = _compute_seqeval_metrics(ft_out.predictions, ft_out.label_ids)
    print(f"Fine-tuned holdout (PyTorch): {finetuned_metrics}")

    # 4. Export ONNX + INT8 quantize + parity check.
    _, int8_path, export_stats = _export_and_quantize_onnx(
        trainer.model,
        processor,
        holdout_ds[:5],
        bundle_dir,
    )
    int8_metrics = _evaluate_onnx_holdout(int8_path, holdout_ds)
    print(f"Fine-tuned holdout (INT8 ONNX): {int8_metrics}")

    metrics_payload = {
        "base_model": BASE_MODEL_ID,
        "dataset_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test_holdout": len(holdout_records),
        },
        "baseline_holdout": baseline_metrics,
        "finetuned_pytorch_holdout": finetuned_metrics,
        "finetuned_int8_onnx_holdout": int8_metrics,
        "onnx_export": export_stats,
    }
    (bundle_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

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
