import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset


VALID_TASKS = {"understanding", "editing"}


@dataclass
class DocumentSample:
    task: str
    prompt: str
    image: Optional[Image.Image] = None
    answer: Optional[str] = None
    target_image: Optional[Image.Image] = None
    meta: Optional[Dict[str, Any]] = None


class DocumentJsonlDataset(Dataset):
    """Simple JSONL dataset for document understanding and image restoration/editing.

    Supported records:
      {"task":"understanding", "image":"in.png", "prompt":"...", "answer":"..."}
      {"task":"editing", "image":"degraded.png", "target_image":"clean.png", "prompt":"..."}
    """

    def __init__(self, jsonl_path: str, image_root: Optional[str] = None):
        self.jsonl_path = jsonl_path
        self.image_root = image_root or os.path.dirname(os.path.abspath(jsonl_path))
        self.records: List[Dict[str, Any]] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                task = record.get("task")
                if task not in VALID_TASKS:
                    raise ValueError(
                        f"{jsonl_path}:{line_no} has invalid task {task!r}; "
                        f"expected one of {sorted(VALID_TASKS)}"
                    )
                if not record.get("prompt"):
                    raise ValueError(f"{jsonl_path}:{line_no} is missing prompt")
                if task == "understanding" and "answer" not in record:
                    raise ValueError(f"{jsonl_path}:{line_no} is missing answer")
                if task == "editing" and "target_image" not in record:
                    raise ValueError(f"{jsonl_path}:{line_no} is missing target_image")
                self.records.append(record)

        if len(self.records) == 0:
            raise ValueError(f"No samples found in {jsonl_path}")

    def __len__(self):
        return len(self.records)

    def _resolve_path(self, path: Optional[str]) -> Optional[str]:
        if path is None:
            return None
        if os.path.isabs(path):
            return path
        return os.path.join(self.image_root, path)

    def _load_image(self, path: Optional[str]) -> Optional[Image.Image]:
        if path is None:
            return None
        return Image.open(self._resolve_path(path)).convert("RGB")

    def __getitem__(self, idx: int) -> DocumentSample:
        record = self.records[idx]
        return DocumentSample(
            task=record["task"],
            prompt=record["prompt"],
            image=self._load_image(record.get("image")),
            answer=record.get("answer"),
            target_image=self._load_image(record.get("target_image")),
            meta={k: v for k, v in record.items() if k not in {"image", "target_image"}},
        )

