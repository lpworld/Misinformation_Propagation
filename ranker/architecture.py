from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


HEAD_NAMES: tuple[str, ...] = ("reply", "retweet", "like", "quote")


@dataclass(frozen=True)
class RankerConfig:

    n_features: int
    hidden_dims: tuple[int, ...] = (32, 16)
    dropout: float = 0.1
    head_names: tuple[str, ...] = field(default_factory=lambda: HEAD_NAMES)


class HeavyRankerStub(nn.Module):

    def __init__(self, config: RankerConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        in_dim = config.n_features
        for h in config.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(config.dropout)]
            in_dim = h
        self.body = nn.Sequential(*layers)

        self.heads = nn.ModuleDict(
            {name: nn.Linear(in_dim, 1) for name in config.head_names}
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.body(x)
        return {name: head(h).squeeze(-1) for name, head in self.heads.items()}

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self.eval()
        logits = self.forward(x)
        return {k: torch.sigmoid(v) for k, v in logits.items()}


__all__ = ["HEAD_NAMES", "RankerConfig", "HeavyRankerStub"]
