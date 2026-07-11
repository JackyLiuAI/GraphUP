from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def scipy_to_torch_sparse(matrix: sp.spmatrix) -> torch.Tensor:
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


class CausalSequenceEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        max_len: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.position = nn.Embedding(max_len, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=4 * hidden_size,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, sequence_embeddings: torch.Tensor, sequence_ids: torch.Tensor) -> torch.Tensor:
        _, length, _ = sequence_embeddings.shape
        positions = torch.arange(length, device=sequence_ids.device)
        hidden = sequence_embeddings + self.position(positions)[None, :, :]
        causal = torch.triu(
            torch.ones(length, length, device=hidden.device, dtype=torch.bool), diagonal=1
        )
        padding = sequence_ids.eq(0)
        hidden = self.encoder(hidden, mask=causal, src_key_padding_mask=padding)
        return self.norm(hidden[:, -1])


class GraphSignalTeacher(nn.Module):
    """Creates slow/fast graph-signal labels directly from an ID sequence."""

    def __init__(
        self,
        neighbor_ids: np.ndarray,
        neighbor_weights: np.ndarray,
        semantic_alpha: float,
        rho_long: float,
        rho_fast: float,
        next_semantic_eta: float,
    ) -> None:
        super().__init__()
        self.register_buffer("neighbor_ids", torch.from_numpy(neighbor_ids).long())
        self.register_buffer("neighbor_weights", torch.from_numpy(neighbor_weights).float())
        self.semantic_alpha = semantic_alpha
        self.rho_long = rho_long
        self.rho_fast = rho_fast
        self.next_semantic_eta = next_semantic_eta

    def _local_signal(
        self, sequence: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        exact = sequence.unsqueeze(-1).eq(candidates.unsqueeze(1)).float()
        neighbor_ids = self.neighbor_ids[sequence]
        neighbor_weights = self.neighbor_weights[sequence]
        neighbor_match = neighbor_ids.unsqueeze(-1).eq(
            candidates[:, None, None, :]
        ).float()
        semantic = (neighbor_match * neighbor_weights.unsqueeze(-1)).sum(dim=2)
        valid = sequence.ne(0).unsqueeze(-1)
        return ((1.0 - self.semantic_alpha) * exact + self.semantic_alpha * semantic) * valid

    def _ema_profile(
        self, local_signal: torch.Tensor, sequence: torch.Tensor, rho: float
    ) -> torch.Tensor:
        length = sequence.shape[1]
        age = torch.arange(length - 1, -1, -1, device=sequence.device)
        weights = torch.pow(torch.tensor(rho, device=sequence.device), age).view(1, -1, 1)
        weights = weights * sequence.ne(0).unsqueeze(-1)
        profile = (local_signal * weights).sum(dim=1)
        return profile / profile.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def forward(
        self,
        sequence: torch.Tensor,
        candidates: torch.Tensor,
        candidate_mask: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        local = self._local_signal(sequence, candidates)
        slow = self._ema_profile(local, sequence, self.rho_long)
        fast = self._ema_profile(local, sequence, self.rho_fast)
        slow_log = torch.log(slow.clamp_min(1e-8))
        residual_log = torch.log(fast.clamp_min(1e-8)) - slow_log

        target_signal = self._local_signal(targets[:, None], candidates).squeeze(1)
        exact = targets[:, None].eq(candidates).float()
        next_target = (1.0 - self.next_semantic_eta) * exact
        next_target += self.next_semantic_eta * target_signal
        next_target *= candidate_mask
        next_target /= next_target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return {
            "slow_log": slow_log.masked_fill(~candidate_mask, 0),
            "residual_log": residual_log.masked_fill(~candidate_mask, 0),
            "next_target": next_target,
        }


class GraphSignalProfiler(nn.Module):
    """Semantic-anchor + behavioral-residual graph user profiling model."""

    def __init__(
        self,
        num_users: int,
        semantic_embeddings: np.ndarray,
        graph: sp.csr_matrix,
        prototypes: np.ndarray,
        neighbor_ids: np.ndarray,
        neighbor_weights: np.ndarray,
        config: dict,
    ) -> None:
        super().__init__()
        num_items = semantic_embeddings.shape[0] - 1
        hidden = int(config["hidden_size"])
        self.num_items = num_items
        self.short_window = int(config["short_window"])
        self.graph_layers = int(config["graph_layers"])
        self.graph_alpha = float(config["graph_alpha"])
        self.prototype_gate_kappa = float(config["prototype_gate_kappa"])

        self.item_id = nn.Embedding(num_items + 1, hidden, padding_idx=0)
        self.user_id = nn.Embedding(num_users, hidden)
        self.register_buffer("semantic_embeddings", torch.from_numpy(semantic_embeddings).float())
        semantic_dim = semantic_embeddings.shape[1]
        self.semantic_adapter = nn.Sequential(
            nn.Linear(semantic_dim, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden)
        )
        self.register_buffer("graph", scipy_to_torch_sparse(graph))
        self.register_buffer("prototypes", torch.from_numpy(prototypes).float())

        encoder_args = dict(
            hidden_size=hidden,
            max_len=int(config["max_len"]),
            num_heads=int(config["num_heads"]),
            num_layers=int(config["num_layers"]),
            dropout=float(config["dropout"]),
        )
        self.long_encoder = CausalSequenceEncoder(**encoder_args)
        self.short_encoder = CausalSequenceEncoder(**encoder_args)
        self.prototype_router = nn.Linear(hidden, prototypes.shape[0])
        self.teacher = GraphSignalTeacher(
            neighbor_ids=neighbor_ids,
            neighbor_weights=neighbor_weights,
            semantic_alpha=float(config["teacher_semantic_alpha"]),
            rho_long=float(config["rho_long"]),
            rho_fast=float(config["rho_fast"]),
            next_semantic_eta=float(config["next_semantic_eta"]),
        )

    def item_table(self) -> torch.Tensor:
        anchor = self.item_id.weight + self.semantic_adapter(self.semantic_embeddings)
        anchor = anchor.clone()
        anchor[0] = 0
        layers = [anchor]
        current = anchor
        for _ in range(self.graph_layers):
            propagated = torch.sparse.mm(self.graph, current)
            current = (1.0 - self.graph_alpha) * anchor + self.graph_alpha * propagated
            layers.append(current)
        return torch.stack(layers).mean(dim=0)

    def _encode(self, sequences: torch.Tensor, user_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        table = self.item_table()
        sequence_embeddings = F.embedding(sequences, table, padding_idx=0)
        long_state = self.long_encoder(sequence_embeddings, sequences) + self.user_id(user_ids)
        short_ids = sequences[:, -self.short_window :]
        short_embeddings = sequence_embeddings[:, -self.short_window :]
        short_state = self.short_encoder(short_embeddings, short_ids)
        return long_state, short_state

    @staticmethod
    def _candidate_scores(state: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bd,bcd->bc", state, candidate_items)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sequences = batch["sequences"]
        candidates = batch["candidates"]
        candidate_mask = batch["candidate_mask"]
        item_table = self.item_table()
        candidate_items = F.embedding(candidates, item_table, padding_idx=0)

        sequence_embeddings = F.embedding(sequences, item_table, padding_idx=0)
        long_state = self.long_encoder(sequence_embeddings, sequences) + self.user_id(batch["user_ids"])
        short_ids = sequences[:, -self.short_window :]
        short_state = self.short_encoder(
            sequence_embeddings[:, -self.short_window :], short_ids
        )
        long_logits = self._candidate_scores(long_state, candidate_items)
        short_logits = self._candidate_scores(short_state, candidate_items)

        prototype_weights = F.softmax(self.prototype_router(long_state), dim=-1)
        candidate_prototypes = self.prototypes[:, candidates].permute(1, 0, 2)
        prototype_logits = torch.einsum("bk,bkc->bc", prototype_weights, candidate_prototypes)
        entropy = -(prototype_weights * prototype_weights.clamp_min(1e-8).log()).sum(-1)
        confidence = 1.0 - entropy / math.log(self.prototypes.shape[0])
        sparsity = torch.exp(-batch["full_lengths"].float() / self.prototype_gate_kappa)
        gate = (sparsity * confidence).clamp(0, 1).unsqueeze(-1)
        enhanced_long_logits = (1.0 - gate) * long_logits + gate * prototype_logits
        logits = enhanced_long_logits + short_logits

        invalid = ~candidate_mask
        return {
            "logits": logits.masked_fill(invalid, -1e9),
            "long_logits": long_logits.masked_fill(invalid, 0),
            "short_logits": short_logits.masked_fill(invalid, 0),
            "prototype_weights": prototype_weights,
            "prototype_gate": gate.squeeze(-1),
        }

    @torch.no_grad()
    def recommend(
        self,
        user_ids: torch.Tensor,
        sequences: torch.Tensor,
        full_lengths: torch.Tensor,
        topk: int = 20,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores the complete item graph with the same long + residual decomposition."""
        item_table = self.item_table()
        sequence_embeddings = F.embedding(sequences, item_table, padding_idx=0)
        long_state = self.long_encoder(sequence_embeddings, sequences) + self.user_id(user_ids)
        short_ids = sequences[:, -self.short_window :]
        short_state = self.short_encoder(
            sequence_embeddings[:, -self.short_window :], short_ids
        )
        self_long = long_state @ item_table.T
        short = short_state @ item_table.T
        prototype_weights = F.softmax(self.prototype_router(long_state), dim=-1)
        prototype_scores = prototype_weights @ self.prototypes
        entropy = -(prototype_weights * prototype_weights.clamp_min(1e-8).log()).sum(-1)
        confidence = 1.0 - entropy / math.log(self.prototypes.shape[0])
        sparsity = torch.exp(-full_lengths.float() / self.prototype_gate_kappa)
        gate = (sparsity * confidence).clamp(0, 1).unsqueeze(-1)
        scores = (1.0 - gate) * self_long + gate * prototype_scores + short
        scores[:, 0] = -torch.inf
        scores.scatter_(1, sequences, -torch.inf)
        return torch.topk(scores, k=topk, dim=-1)
