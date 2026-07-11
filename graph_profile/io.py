from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ItemRecord:
    item_id: int
    text: str
    image: str


def load_items(path: str | Path) -> list[ItemRecord]:
    records: list[ItemRecord] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            records.append(
                ItemRecord(
                    item_id=int(row["item_id"]),
                    text=str(row.get("text", "")),
                    image=str(row["image"]),
                )
            )
    records.sort(key=lambda x: x.item_id)
    expected = list(range(1, len(records) + 1))
    actual = [x.item_id for x in records]
    if actual != expected:
        raise ValueError("item_id must be contiguous and start at 1; 0 is reserved for padding")
    return records


def load_sequences(path: str | Path) -> list[list[int]]:
    sequences: dict[int, list[int]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            user_id = int(row["user_id"])
            sequences[user_id] = [int(i) for i in row["items"]]
    expected = list(range(len(sequences)))
    if sorted(sequences) != expected:
        raise ValueError("user_id must be contiguous and start at 0")
    return [sequences[u] for u in expected]


class PrefixSequenceDataset(Dataset):
    """Expands every sequence into all causal prefix -> next-item samples."""

    def __init__(
        self,
        sequences: list[list[int]],
        max_len: int,
        num_items: int,
        anchor_neighbors: np.ndarray,
        num_graph_negatives: int,
        num_random_negatives: int,
        prototype_weights: np.ndarray | None = None,
        dense_mask: np.ndarray | None = None,
    ) -> None:
        self.sequences = sequences
        self.max_len = max_len
        self.num_items = num_items
        self.anchor_neighbors = anchor_neighbors
        self.num_graph_negatives = num_graph_negatives
        self.num_random_negatives = num_random_negatives
        self.prototype_weights = prototype_weights
        self.dense_mask = dense_mask
        self.samples = [
            (u, t)
            for u, seq in enumerate(sequences)
            for t in range(1, len(seq))
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        user_id, t = self.samples[index]
        full_prefix = self.sequences[user_id][:t]
        prefix = full_prefix[-self.max_len :]
        target = self.sequences[user_id][t]
        seq = np.zeros(self.max_len, dtype=np.int64)
        seq[-len(prefix) :] = prefix

        graph = self.anchor_neighbors[target, : self.num_graph_negatives]
        forbidden = set(full_prefix)
        forbidden.add(target)
        negatives: list[int] = []
        while len(negatives) < self.num_random_negatives:
            value = int(np.random.randint(1, self.num_items + 1))
            if value not in forbidden:
                forbidden.add(value)
                negatives.append(value)
        candidates = np.asarray([target, *graph.tolist(), *negatives], dtype=np.int64)
        candidates = np.unique(candidates, return_index=True)[1]
        raw = np.asarray([target, *graph.tolist(), *negatives], dtype=np.int64)
        candidates = raw[np.sort(candidates)]

        out = {
            "user_ids": torch.tensor(user_id),
            "sequences": torch.from_numpy(seq),
            "lengths": torch.tensor(len(prefix)),
            "full_lengths": torch.tensor(len(full_prefix)),
            "candidates": torch.from_numpy(candidates),
            "targets": torch.tensor(target),
        }
        if self.prototype_weights is not None:
            out["mature_prototype_weights"] = torch.from_numpy(
                self.prototype_weights[user_id].astype(np.float32)
            )
            out["is_dense_user"] = torch.tensor(bool(self.dense_mask[user_id]))
        return out


def collate_prefix_batch(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_candidates = max(row["candidates"].numel() for row in rows)
    batch: dict[str, list[torch.Tensor]] = {}
    for row in rows:
        for key, value in row.items():
            if key != "candidates":
                batch.setdefault(key, []).append(value)
    output = {key: torch.stack(values) for key, values in batch.items()}
    candidates = torch.zeros(len(rows), max_candidates, dtype=torch.long)
    candidate_mask = torch.zeros(len(rows), max_candidates, dtype=torch.bool)
    for n, row in enumerate(rows):
        width = row["candidates"].numel()
        candidates[n, :width] = row["candidates"]
        candidate_mask[n, :width] = True
    output["candidates"] = candidates
    output["candidate_mask"] = candidate_mask
    return output

