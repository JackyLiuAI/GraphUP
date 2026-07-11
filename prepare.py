from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml

from graph_profile.graph import (
    build_behavior_residual,
    build_semantic_anchor,
    save_anchor_assets,
)
from graph_profile.io import load_items, load_sequences
from graph_profile.prototypes import (
    build_mature_profiles,
    learn_graph_prototypes,
    save_prototype_assets,
)
from graph_profile.semantic import OneShotMultimodalEmbedder


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths(config: dict) -> dict[str, Path]:
    root = Path(config["data_dir"])
    root.mkdir(parents=True, exist_ok=True)
    return {
        "root": root,
        "items": root / config["item_file"],
        "interactions": root / config["interaction_file"],
        "semantic": root / config["semantic_embedding_file"],
        "anchor": root / config["anchor_file"],
        "behavior": root / config["behavior_file"],
        "prototypes": root / config["prototype_file"],
    }


def extract_semantics(config: dict, p: dict[str, Path]) -> None:
    items = load_items(p["items"])
    embedder = OneShotMultimodalEmbedder(
        config["multimodal_model"], max_length=int(config["semantic_max_length"])
    )
    embedder.encode(items, p["semantic"], batch_size=int(config["semantic_batch_size"]))


def build_graphs(config: dict, p: dict[str, Path]) -> None:
    semantic = np.load(p["semantic"])
    sequences = load_sequences(p["interactions"])
    anchor, neighbors, weights = build_semantic_anchor(
        semantic,
        topk=int(config["anchor_topk"]),
        temperature=float(config["anchor_temperature"]),
    )
    save_anchor_assets(p["anchor"], anchor, neighbors, weights)
    behavior = build_behavior_residual(
        sequences, num_items=semantic.shape[0] - 1, window=int(config["behavior_window"])
    )
    sp.save_npz(p["behavior"], behavior)


def build_prototypes(config: dict, p: dict[str, Path]) -> None:
    sequences = load_sequences(p["interactions"])
    anchor = sp.load_npz(p["anchor"]).tocsr()
    mature, dense_ids, _ = build_mature_profiles(
        sequences,
        anchor,
        dense_threshold=int(config["dense_user_threshold"]),
        semantic_alpha=float(config["teacher_semantic_alpha"]),
    )
    prototypes, dense_weights = learn_graph_prototypes(
        mature,
        anchor,
        num_prototypes=int(config["num_prototypes"]),
        smooth_steps=int(config["prototype_smooth_steps"]),
        smooth_alpha=float(config["prototype_smooth_alpha"]),
        seed=int(config["seed"]),
    )
    save_prototype_assets(
        p["prototypes"], prototypes, dense_ids, dense_weights, num_users=len(sequences)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["semantic", "graph", "prototype", "all"])
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    p = paths(config)
    if args.stage in {"semantic", "all"}:
        extract_semantics(config, p)
    if args.stage in {"graph", "all"}:
        build_graphs(config, p)
    if args.stage in {"prototype", "all"}:
        build_prototypes(config, p)


if __name__ == "__main__":
    main()

