# InternVL-U Training Code

Training scaffold for InternVL-U, focused on document image understanding and document restoration/editing.

This repository is a fork/extension of the public InternVL-U inference release. It adds a `train/` package with a JSONL dataset, collator, loss functions, checkpoint helpers, and a training entry point. The implementation is also inspired by BAGEL-style unified multimodal training, where language understanding and visual generation/editing objectives are handled in one workflow.

## Highlights

- Adds training code for InternVL-U while reusing the original model, processor, and pipeline components.
- Supports document understanding samples with text answers.
- Supports document restoration/editing samples with target images.
- Provides a small example config in `train/configs/doc_train_example.json`.
- Keeps generated results, checkpoints, datasets, and logs out of git by default.

## Repository layout

```text
internvlu/                  Original InternVL-U model and inference code
train/
  train_internvlu_doc.py    Training entry point
  arguments.py              Training/config dataclasses
  dataset_doc.py            JSONL dataset loader
  collator_doc.py           Batch collation logic
  losses.py                 Understanding and editing loss helpers
  checkpoint.py             Checkpoint saving helpers
  configs/
    doc_train_example.json  Example training config
assets/                     Original InternVL-U demo assets
requirements.txt            Python dependencies
```

## Installation

```bash
git clone https://github.com/zihanHuang416/InternVL-U-training-code.git
cd InternVL-U-training-code
pip install -r requirements.txt
```

Download the InternVL-U checkpoint from the original model release and set `model_path` in your training config.

## Data format

Training data is provided as JSONL, one JSON object per line.

Understanding sample:

```json
{"task":"understanding","image":"doc.png","prompt":"Read the invoice total.","answer":"The invoice total is 123.45 USD."}
```

Editing/restoration sample:

```json
{"task":"editing","image":"degraded.png","target_image":"clean.png","prompt":"Restore the document image. Remove blur, shadow, and noise while preserving all text."}
```

Relative image paths are resolved against `image_root`. If `image_root` is not set, they are resolved relative to the JSONL file.

## Training

Edit `train/configs/doc_train_example.json` for your checkpoint, JSONL file, output directory, and optimization settings.

Single GPU:

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
python train/train_internvlu_doc.py train/configs/doc_train_example.json
```

Multiple GPUs:

```bash
torchrun --nproc_per_node=2 train/train_internvlu_doc.py train/configs/doc_train_example.json
```

More details are in [`train/README.md`](train/README.md).

## Notes

- `results/`, checkpoints, datasets, logs, and model weights are ignored by git.
- The VAE is frozen by default in the example training setup.
- Mixed edit resolutions in one batch are not supported; use `batch_size=1` or set fixed `edit_height` and `edit_width`.
- This is training scaffolding intended for experimentation and further validation with real checkpoints and datasets.

## Acknowledgements

This work builds on the original [InternVL-U](https://github.com/OpenGVLab/InternVL-U) project by OpenGVLab / Shanghai AI Laboratory. The training organization references ideas from BAGEL-style unified multimodal training.

## License

This repository keeps the original InternVL-U license. See [`LICENSE`](LICENSE) for details.
