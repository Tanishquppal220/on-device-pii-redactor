# Colab Fine-Tuning Guide (`LayoutLMv3` → INT8 ONNX)

## 1. Run in Google Colab (GPU)
1. Enable GPU (`Runtime → Change runtime type → T4 GPU`).
2. Clone/upload this repository (at least `training/`) and install Colab-only training dependencies:
   ```bash
   !pip install -q "transformers>=4.44" "datasets>=3.0" "accelerate>=0.34" \
     "seqeval>=1.2" "onnx>=1.16" "onnxruntime>=1.19" "pillow>=10.0"
   ```
3. Run the fine-tuning + INT8 ONNX export pipeline:
   ```bash
   !python training/colab_finetune_layoutlmv3.py --work-dir colab_artifacts
   ```
4. Download `colab_artifacts/pii_ner_onnx.zip`.

## 2. Plug Weights Into This Repo (Local Laptop)
Extract `pii_ner_onnx.zip` into `models/pii_ner_onnx/` so it contains:
```text
models/pii_ner_onnx/
├── model.int8.onnx
├── tokenizer.json
├── label_map.json
└── metrics.json
```
*(Binary `.onnx` files are gitignored; `metrics.json` and `label_map.json` document your Before vs. After F1 scores.)*
