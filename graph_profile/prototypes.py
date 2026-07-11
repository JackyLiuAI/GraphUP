from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import NMF


def build_mature_profiles(
    sequences: list[list[int]],
    anchor: sp.csr_matrix,
    dense_threshold: int,
    semantic_alpha: float,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    dense_users = np.asarray([len(seq) >= dense_threshold for seq in sequences])
    selected = np.flatnonzero(dense_users)
    rows: list[sp.csr_matrix] = []
    identity = sp.eye(anchor.shape[0], format="csr", dtype=np.float32)
    local_signal = (1.0 - semantic_alpha) * identity + semantic_alpha * anchor
    for user_id in selected:
        seq = sequences[user_id]
        time_weights = np.power(0.95, np.arange(len(seq) - 1, -1, -1)).astype(np.float32)
        profile = sp.csr_matrix((1, anchor.shape[0]), dtype=np.float32)
        for item, weight in zip(seq, time_weights):
            profile += weight * local_signal.getrow(item)
        total = float(profile.sum())
        rows.append(profile / max(total, 1e-12))
    return sp.vstack(rows, format="csr"), selected, dense_users


def learn_graph_prototypes(
    mature_profiles: sp.csr_matrix,
    anchor: sp.csr_matrix,
    num_prototypes: int,
    smooth_steps: int,
    smooth_alpha: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    init = "nndsvda" if num_prototypes <= min(mature_profiles.shape) else "random"
    nmf = NMF(
        n_components=num_prototypes,
        init=init,
        solver="mu",
        beta_loss="kullback-leibler",
        max_iter=300,
        random_state=seed,
    )
    user_weights = nmf.fit_transform(mature_profiles)
    prototypes = nmf.components_.astype(np.float32)
    for _ in range(smooth_steps):
        prototypes = (
            (1.0 - smooth_alpha) * prototypes
            + smooth_alpha * (anchor @ prototypes.T).T
        )
    prototypes[:, 0] = 0
    prototypes /= prototypes.sum(axis=1, keepdims=True).clip(min=1e-12)
    user_weights /= user_weights.sum(axis=1, keepdims=True).clip(min=1e-12)
    return prototypes.astype(np.float32), user_weights.astype(np.float32)


def save_prototype_assets(
    path: str | Path,
    prototypes: np.ndarray,
    dense_user_ids: np.ndarray,
    dense_weights: np.ndarray,
    num_users: int,
) -> None:
    all_weights = np.zeros((num_users, prototypes.shape[0]), dtype=np.float32)
    all_weights[dense_user_ids] = dense_weights
    normalized = dense_weights / dense_weights.sum(axis=1, keepdims=True).clip(min=1e-12)
    entropy = -(normalized * np.log(normalized.clip(min=1e-12))).sum(axis=1)
    confidence = 1.0 - entropy / np.log(prototypes.shape[0])
    all_confidence = np.zeros(num_users, dtype=np.float32)
    all_confidence[dense_user_ids] = confidence
    np.savez(
        path,
        prototypes=prototypes,
        user_weights=all_weights,
        confidence=all_confidence,
        dense_user_ids=dense_user_ids,
    )
