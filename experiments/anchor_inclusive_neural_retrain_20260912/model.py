#!/usr/bin/env python3
"""Audited content-transferable sequential baselines for NB-02."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils.rnn import pack_padded_sequence


MODEL_FAMILIES = ("sasrec-sbert", "gru4rec-sbert")


def right_padded_lengths(valid_mask: torch.Tensor) -> torch.Tensor:
    """Return lengths after proving that every row is nonempty and right padded."""
    if valid_mask.ndim != 2 or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a boolean [batch, length] tensor")
    lengths = valid_mask.sum(dim=1)
    if bool((lengths <= 0).any()):
        raise ValueError("empty sequence is not allowed")
    positions = torch.arange(valid_mask.shape[1], device=valid_mask.device)[None, :]
    expected = positions < lengths[:, None]
    if not torch.equal(valid_mask, expected):
        raise ValueError("valid_mask must describe contiguous right-padded sequences")
    return lengths


class SharedContentSequential(torch.nn.Module):
    """Common frozen-text projection used for both inputs and catalog outputs."""

    family: str

    def __init__(
        self,
        *,
        input_dim: int = 384,
        model_dim: int = 128,
        max_seq_len: int = 50,
        dropout: float = 0.2,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or model_dim <= 0 or max_seq_len <= 0:
            raise ValueError("model dimensions and maximum sequence length must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.item_projection = torch.nn.Linear(input_dim, model_dim)
        self.item_norm = torch.nn.LayerNorm(model_dim)
        self.output_norm = torch.nn.LayerNorm(model_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.temperature = float(temperature)
        self.config: dict[str, Any] = {
            "input_dim": int(input_dim),
            "model_dim": int(model_dim),
            "max_seq_len": int(max_seq_len),
            "dropout": float(dropout),
            "temperature": float(temperature),
        }

    def project_items(self, base_embeddings: torch.Tensor) -> torch.Tensor:
        if base_embeddings.shape[-1] != self.config["input_dim"]:
            raise ValueError("item embedding dimension differs from model input dimension")
        projected = self.item_norm(self.item_projection(base_embeddings))
        return torch.nn.functional.normalize(projected, dim=-1)

    def _validate_sequences(
        self, base_sequences: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        if base_sequences.ndim != 3:
            raise ValueError("base_sequences must have shape [batch, length, input_dim]")
        if base_sequences.shape[:2] != valid_mask.shape:
            raise ValueError("sequence and mask shapes differ")
        if base_sequences.shape[1] > self.config["max_seq_len"]:
            raise ValueError("sequence exceeds configured maximum")
        if base_sequences.shape[2] != self.config["input_dim"]:
            raise ValueError("sequence embedding dimension differs from model input dimension")
        return right_padded_lengths(valid_mask)

    def encode_sequences(
        self, base_sequences: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError

    def score_items(
        self,
        base_sequences: torch.Tensor,
        valid_mask: torch.Tensor,
        candidate_base_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        users = self.encode_sequences(base_sequences, valid_mask)
        items = self.project_items(candidate_base_embeddings)
        return users @ items.T

    def contrastive_logits(
        self,
        base_sequences: torch.Tensor,
        valid_mask: torch.Tensor,
        positive_base_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return self.score_items(
            base_sequences, valid_mask, positive_base_embeddings
        ) / self.temperature


class SASRecSBERT(SharedContentSequential):
    """Causal SASRec encoder with shared SBERT-derived item projection."""

    family = "sasrec-sbert"

    def __init__(
        self,
        *,
        input_dim: int = 384,
        model_dim: int = 128,
        max_seq_len: int = 50,
        dropout: float = 0.2,
        temperature: float = 0.1,
        layers: int = 2,
        heads: int = 4,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            model_dim=model_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
            temperature=temperature,
        )
        if layers <= 0 or heads <= 0 or model_dim % heads:
            raise ValueError("SASRec layers/heads must be positive and heads must divide model_dim")
        self.position = torch.nn.Embedding(max_seq_len, model_dim)
        block = torch.nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = torch.nn.TransformerEncoder(block, num_layers=layers)
        self.config.update({"layers": int(layers), "heads": int(heads)})

    def encode_token_states(
        self, base_sequences: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = self._validate_sequences(base_sequences, valid_mask)
        length = base_sequences.shape[1]
        positions = self.position(torch.arange(length, device=base_sequences.device))[None]
        values = self.dropout(self.project_items(base_sequences) + positions)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=base_sequences.device),
            diagonal=1,
        )
        states = self.encoder(
            values,
            mask=causal_mask,
            src_key_padding_mask=~valid_mask,
        )
        return states, lengths

    def encode_sequences(
        self, base_sequences: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        states, lengths = self.encode_token_states(base_sequences, valid_mask)
        rows = torch.arange(states.shape[0], device=states.device)
        output = self.output_norm(states[rows, lengths - 1])
        return torch.nn.functional.normalize(output, dim=-1)


class GRU4RecSBERT(SharedContentSequential):
    """Length-correct packed GRU over explicitly right-padded content sequences."""

    family = "gru4rec-sbert"

    def __init__(
        self,
        *,
        input_dim: int = 384,
        model_dim: int = 128,
        max_seq_len: int = 50,
        dropout: float = 0.2,
        temperature: float = 0.1,
        layers: int = 1,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            model_dim=model_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
            temperature=temperature,
        )
        if layers <= 0:
            raise ValueError("GRU layers must be positive")
        self.gru = torch.nn.GRU(
            input_size=model_dim,
            hidden_size=model_dim,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.config.update({"layers": int(layers)})

    def encode_sequences(
        self, base_sequences: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        lengths = self._validate_sequences(base_sequences, valid_mask)
        projected = self.dropout(self.project_items(base_sequences))
        packed = pack_padded_sequence(
            projected,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, final = self.gru(packed)
        output = self.output_norm(final[-1])
        return torch.nn.functional.normalize(output, dim=-1)


def build_model(family: str, **config: Any) -> SharedContentSequential:
    normalized = family.lower()
    if normalized == SASRecSBERT.family:
        return SASRecSBERT(**config)
    if normalized == GRU4RecSBERT.family:
        return GRU4RecSBERT(**config)
    raise ValueError(f"unknown model family: {family}")
