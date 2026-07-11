from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from .io import ItemRecord


class _ItemContentDataset(Dataset):
    def __init__(self, items: list[ItemRecord]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[int, str, Image.Image]:
        item = self.items[index]
        image = Image.open(item.image).convert("RGB")
        return item.item_id, item.text, image


class OneShotMultimodalEmbedder:
    """Calls an MLLM once per item and persists the pooled semantic anchor."""

    def __init__(self, model_name: str, max_length: int = 512) -> None:
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        ).eval()
        self.max_length = max_length

    @torch.inference_mode()
    def encode(self, items: list[ItemRecord], output: str | Path, batch_size: int = 4) -> None:
        loader = DataLoader(
            _ItemContentDataset(items),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda x: x,
        )
        all_embeddings: list[np.ndarray] = []
        for batch in tqdm(loader, desc="one-shot multimodal item encoding"):
            texts = []
            images = []
            for _, text, image in batch:
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": (
                            "Represent this item for recommendation. Preserve category, "
                            "attributes, function, style and use scenario. Item text: " + text
                        )},
                    ],
                }]
                texts.append(
                    self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False
                    )
                )
                images.append(image)
            inputs = self.processor(
                text=texts,
                images=images,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.model.device)
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
            hidden = outputs.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = F.normalize(pooled.float(), dim=-1)
            all_embeddings.append(pooled.cpu().numpy())

        semantic = np.concatenate(all_embeddings, axis=0).astype(np.float32)
        padding = np.zeros((1, semantic.shape[1]), dtype=np.float32)
        np.save(output, np.concatenate([padding, semantic], axis=0))

