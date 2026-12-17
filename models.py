import torch
import torch.nn as nn
import torch.nn.functional as F

from config import SimConfig


class DeepSetsD3QN(nn.Module):
    """
    Permutation-equivariant Dueling Double DQN:
      - Shared car encoder f_phi(s_car_i, s_call) -> h_i
      - Permutation-invariant fleet pooling (mean, max) -> (h_bar, h_max)
      - Dueling heads for V(s), A(s, car_i), and A(s, DONE)
    """

    def __init__(self, cfg: SimConfig, hidden_dim: int = 64):
        super().__init__()
        self.cfg = cfg
        car_in = cfg.car_dim + cfg.call_dim
        ctx_in = cfg.global_dim + cfg.call_dim + 2 * hidden_dim

        self.car_encoder = nn.Sequential(
            nn.Linear(car_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.value_head = nn.Sequential(
            nn.Linear(ctx_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.car_adv_head = nn.Sequential(
            nn.Linear(ctx_in + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.done_adv_head = nn.Sequential(
            nn.Linear(ctx_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        s_global: torch.Tensor,  # (B, global_dim)
        s_call: torch.Tensor,    # (B, call_dim)
        s_cars: torch.Tensor,    # (B, K, car_dim)
        valid_mask: torch.Tensor # (B, K + 1) bool
    ) -> torch.Tensor:
        bsz, num_cars, _ = s_cars.shape
        call_rep = s_call.unsqueeze(1).expand(bsz, num_cars, -1)

        # Shared per-car embeddings
        h = self.car_encoder(torch.cat([s_cars, call_rep], dim=-1))  # (B, K, H)
        h_mean = h.mean(dim=1)                                       # (B, H)
        h_max = h.max(dim=1).values                                  # (B, H)

        ctx = torch.cat([s_global, s_call, h_mean, h_max], dim=-1)   # (B, ctx_in)
        value = self.value_head(ctx)                                 # (B, 1)

        ctx_rep = ctx.unsqueeze(1).expand(bsz, num_cars, -1)
        adv_cars = self.car_adv_head(torch.cat([ctx_rep, h], dim=-1)).squeeze(-1)  # (B, K)
        adv_done = self.done_adv_head(ctx)                                         # (B, 1)

        adv = torch.cat([adv_cars, adv_done], dim=-1)  # (B, K + 1)

        # Masked dueling combination
        masked_adv = adv.masked_fill(~valid_mask, 0.0)
        valid_counts = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        mean_adv = masked_adv.sum(dim=-1, keepdim=True) / valid_counts
        q = value + (adv - mean_adv)
        return q.masked_fill(~valid_mask, -1e9)


class FlatMLPD3QN(nn.Module):
    """Standard Flat-MLP D3QN baseline (same features concatenated across k cars)."""

    def __init__(self, cfg: SimConfig, hidden_dim: int = 128):
        super().__init__()
        in_dim = cfg.global_dim + cfg.call_dim + cfg.num_cars * cfg.car_dim
        out_dim = cfg.num_cars + 1

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)
        self.adv_head = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        s_global: torch.Tensor,
        s_call: torch.Tensor,
        s_cars: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        flat = torch.cat([s_global, s_call, s_cars.flatten(start_dim=1)], dim=-1)
        z = self.trunk(flat)
        value = self.value_head(z)
        adv = self.adv_head(z)

        masked_adv = adv.masked_fill(~valid_mask, 0.0)
        valid_counts = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        mean_adv = masked_adv.sum(dim=-1, keepdim=True) / valid_counts
        q = value + (adv - mean_adv)
        return q.masked_fill(~valid_mask, -1e9)


def build_q_network(cfg: SimConfig, arch: str, hidden_dim: int) -> nn.Module:
    if arch == "deepsets":
        return DeepSetsD3QN(cfg, hidden_dim=hidden_dim)
    if arch == "flat_mlp":
        return FlatMLPD3QN(cfg, hidden_dim=hidden_dim * 2)
    raise ValueError(f"Unknown architecture: {arch}")