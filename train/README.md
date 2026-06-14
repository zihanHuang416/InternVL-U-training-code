# InternVL-U Training Code

This directory contains a lightweight training scaffold for InternVL-U. It is intended as a practical starting point for document image understanding and document restoration/editing experiments while reusing the original InternVL-U model, processor, and pipeline components.

The code is based on the public InternVL-U inference release and is inspired by BAGEL-style unified multimodal training, where language understanding and visual generation/editing objectives can be organized under one training entry point.

## What is included

- `train_internvlu_doc.py`: main training entry point.
- `arguments.py`: dataclass-based configuration loading.
- `dataset_doc.py`: JSONL dataset for understanding and editing/restoration samples.
- `collator_doc.py`: batch collation for text, source images, and target images.
- `losses.py`: training losses, including the isolated editing/generation loss path.
- `checkpoint.py`: checkpoint saving helpers.
- `configs/doc_train_example.json`: minimal example configuration.

## Data format

Each training file is JSONL, with one JSON object per line.

Understanding sample:

```json
{"task":"understanding","image":"doc.png","prompt":"Read the invoice total.","answer":"The invoice total is 123.45 USD."}
```

Editing or restoration sample:

```json
{"task":"editing","image":"degraded.png","target_image":"clean.png","prompt":"Restore the document image. Remove blur, shadow, and noise while preserving all text."}
```

Relative image paths are resolved against `image_root`. If `image_root` is omitted, paths are resolved relative to the JSONL file directory.

## Quick start

Install the repository requirements from the project root:

```bash
pip install -r requirements.txt
```

Run a single-GPU smoke test:

```bash
cd InternVL-U-training-code
export PYTHONPATH=$PWD:$PYTHONPATH
python train/train_internvlu_doc.py train/configs/doc_train_example.json
```

Run with torchrun:

```bash
torchrun --nproc_per_node=2 train/train_internvlu_doc.py train/configs/doc_train_example.json
```

## Notes

- The VAE is frozen by default.
- Mixed edit resolutions in one batch are not supported. Use `batch_size=1` or set `edit_height` and `edit_width`.
- Checkpoints are written to `output_dir/step-XXXXXXX`.
- Large artifacts such as checkpoints, logs, datasets, and generated results should stay outside git.

## Acknowledgements

This training scaffold builds on InternVL-U and references ideas from BAGEL-style unified multimodal training.
