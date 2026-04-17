import torch
from torch import nn


class RWKVTemporalMixer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

        self.time_mix_k = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.time_mix_v = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, dim), 0.5))

        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

        self.time_decay = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, J, C = x.shape

        x = x.permute(0, 2, 1, 3).contiguous().view(B * J, T, C)

        x_shift = torch.cat(
            [torch.zeros_like(x[:, :1, :]), x[:, :-1, :]],
            dim=1
        )

        xk = x * self.time_mix_k + x_shift * (1.0 - self.time_mix_k)
        xv = x * self.time_mix_v + x_shift * (1.0 - self.time_mix_v)
        xr = x * self.time_mix_r + x_shift * (1.0 - self.time_mix_r)

        k = torch.tanh(self.key(xk))
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))

        kv = k * v  # [BJ, T, C]

        decay = torch.sigmoid(self.time_decay).view(1, 1, C)

        # ↓↓↓ ここが核心（ループ除去） ↓↓↓

        weights = torch.cumprod(
            torch.cat([torch.ones_like(decay), decay.repeat(1, T-1, 1)], dim=1),
            dim=1
        )  # [1, T, C]

        weighted_kv = kv * weights
        state = torch.cumsum(weighted_kv, dim=1)

        # normalize（爆発防止）
        state = state / (weights + 1e-6)

        y = r * state

        y = self.output(y)
        y = y.view(B, J, T, C).permute(0, 2, 1, 3).contiguous()
        return y

"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, J, C = x.shape
        assert C == self.dim

        x = x.permute(0, 2, 1, 3).contiguous().view(B * J, T, C)

        x_shift = torch.cat(
            [torch.zeros_like(x[:, :1, :]), x[:, :-1, :]],
            dim=1
        )

        xk = x * self.time_mix_k + x_shift * (1.0 - self.time_mix_k)
        xv = x * self.time_mix_v + x_shift * (1.0 - self.time_mix_v)
        xr = x * self.time_mix_r + x_shift * (1.0 - self.time_mix_r)

        k = torch.tanh(self.key(xk))
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))

        decay = torch.sigmoid(self.time_decay).view(1, C)
        state = torch.zeros(B * J, C, device=x.device, dtype=x.dtype)
        y_out = torch.zeros(B * J, T, C, device=x.device, dtype=x.dtype)

        for t in range(T):
            kv = k[:, t, :] * v[:, t, :]
            state = decay * state + (1.0 - decay) * kv
            y_out[:, t, :] = r[:, t, :] * state

        y = self.output(y_out)
        y = y.view(B, J, T, C).permute(0, 2, 1, 3).contiguous()
        return y
"""
