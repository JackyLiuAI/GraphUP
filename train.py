from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from graph_profile.graph import combine_graphs
from graph_profile.io import PrefixSequenceDataset, collate_prefix_batch, load_sequences
from graph_profile.losses import compute_losses
from graph_profile.model import GraphSignalProfiler


def move_to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="checkpoints/graph_signal_profiler.pt")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root = Path(config["data_dir"])
    semantic = np.load(root / config["semantic_embedding_file"])
    sequences = load_sequences(root / config["interaction_file"])
    anchor_path = root / config["anchor_file"]
    anchor = sp.load_npz(anchor_path).tocsr()
    behavior = sp.load_npz(root / config["behavior_file"]).tocsr()
    graph = combine_graphs(anchor, behavior, float(config["anchor_mix"]))
    neighbor_data = np.load(anchor_path.with_suffix(".neighbors.npz"))
    prototype_data = np.load(root / config["prototype_file"])
    dense_mask = np.zeros(len(sequences), dtype=bool)
    dense_mask[prototype_data["dense_user_ids"]] = True

    dataset = PrefixSequenceDataset(
        sequences=sequences,
        max_len=int(config["max_len"]),
        num_items=semantic.shape[0] - 1,
        anchor_neighbors=neighbor_data["neighbors"],
        num_graph_negatives=int(config["num_graph_negatives"]),
        num_random_negatives=int(config["num_random_negatives"]),
        prototype_weights=prototype_data["user_weights"],
        dense_mask=dense_mask,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        collate_fn=collate_prefix_batch,
        pin_memory=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphSignalProfiler(
        num_users=len(sequences),
        semantic_embeddings=semantic,
        graph=graph,
        prototypes=prototype_data["prototypes"],
        neighbor_ids=neighbor_data["neighbors"],
        neighbor_weights=neighbor_data["weights"],
        config=config,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        progress = tqdm(loader, desc=f"epoch {epoch}")
        for raw_batch in progress:
            batch = move_to(raw_batch, device)
            output = model(batch)
            losses = compute_losses(
                model,
                batch,
                output,
                lambda_long=float(config["lambda_long"]),
                lambda_short=float(config["lambda_short"]),
                lambda_prototype=float(config["lambda_prototype"]),
                prototype_short_cutoff=int(config["prototype_short_cutoff"]),
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            progress.set_postfix({key: f"{value.item():.4f}" for key, value in losses.items()})

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "config": config, "epoch": epoch}, output_path
        )


if __name__ == "__main__":
    main()

