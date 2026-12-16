"""Encoders for sparse MIDAS station observations."""

import torch
from torch import nn


class MaskedStationSetEncoder(nn.Module):
    """Encode a fixed set of station tokens with a shared MLP and masked mean.

    Each token contains normalized hourly GHI, east/north offset, age, and a
    validity indicator. Invalid stations are excluded from pooling, and the
    valid fraction is appended so the downstream model can distinguish sparse
    from dense station coverage.
    """

    def __init__(
        self,
        in_features: int = 5,
        station_embedding_dim: int = 32,
        out_features: int = 64,
    ) -> None:
        super().__init__()
        if in_features != 5:
            raise ValueError(f"Expected five MIDAS token features, got {in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.station_mlp = nn.Sequential(
            nn.Linear(in_features, station_embedding_dim),
            nn.ReLU(),
            nn.Linear(station_embedding_dim, station_embedding_dim),
            nn.ReLU(),
        )
        self.pool_projection = nn.Sequential(
            nn.Linear(station_embedding_dim + 1, out_features),
            nn.ReLU(),
        )

    def forward(self, stations: torch.Tensor) -> torch.Tensor:
        """Return one pooled embedding per batch item."""
        if stations.ndim != 3 or stations.shape[-1] != self.in_features:
            raise ValueError(
                "MIDAS station input must have shape [batch, stations, 5]; "
                f"received {tuple(stations.shape)}"
            )
        valid = stations[..., 4:5].clamp(0, 1)
        encoded = self.station_mlp(stations)
        count = valid.sum(dim=1)
        pooled = (encoded * valid).sum(dim=1) / count.clamp_min(1.0)
        fraction = valid.mean(dim=1)
        return self.pool_projection(torch.cat((pooled, fraction), dim=1))
