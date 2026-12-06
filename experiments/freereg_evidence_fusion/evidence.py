"""Fuse normalized candidate scores from two frozen descriptors."""
import math

import torch
from torch import nn


class CandidateEvidence(nn.Module):
    def __init__(self, mode='equal', temperature=0.1, block_size=128):
        super().__init__()
        if mode not in ('equal', 'concentration', 'rank') or temperature <= 0 or block_size < 1:
            raise ValueError('invalid fusion settings')
        self.mode = mode
        self.temperature = temperature
        self.block_size = block_size

    @staticmethod
    def _rank_score(distance):
        vals, order = distance.sort(dim=1)
        starts = torch.ones_like(vals, dtype=torch.bool)
        starts[:, 1:] = vals[:, 1:] != vals[:, :-1]
        ranks = torch.arange(1, vals.shape[1] + 1, device=vals.device)
        ranks = torch.where(starts, ranks, 0).cummax(dim=1).values
        return torch.empty_like(vals).scatter_(1, order, 1 / (60 + ranks.to(vals.dtype)))

    def _direction(self, a, b, cut):
        winners, stats = [], []
        for start in range(0, len(a), self.block_size):
            squared = (a[start:start+self.block_size, None] - b[None]).square()
            d1, d2 = squared[..., :cut].sum(-1), squared[..., cut:].sum(-1)
            if self.mode == 'rank':
                winners.append((self._rank_score(d1) + self._rank_score(d2)).argmax(1))
                continue
            first = torch.log_softmax(-d1 / self.temperature, dim=1)
            second = torch.log_softmax(-d2 / self.temperature, dim=1)
            p, q = first.exp(), second.exp()
            if len(b) == 1:
                alpha, beta = torch.zeros_like(p[:, 0]), torch.zeros_like(q[:, 0])
            else:
                norm = math.log(len(b))
                alpha = (1 + (p * first).sum(1) / norm).clamp(0, 1)
                beta = (1 + (q * second).sum(1) / norm).clamp(0, 1)
            stats.append(torch.stack((alpha, beta), dim=1))
            if self.mode == 'concentration':
                total = alpha + beta
                w = torch.where(total > 1e-6, alpha / total.clamp_min(1e-6), 0.5)
                scores = w[:, None] * p + (1 - w[:, None]) * q
            else:
                scores = p + q  # factor 1/2 does not change the ranking
            winners.append(scores.argmax(1))
        return torch.cat(winners), torch.cat(stats) if stats else None

    @torch.no_grad()
    def forward(self, source, target, diffusion_dim):
        if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
            raise ValueError('feature matrices must have the same dimension')
        if not 0 < diffusion_dim < source.shape[1]:
            raise ValueError('expected distinct diffusion and geometry slices')
        if not len(source) or not len(target):
            return torch.empty((0, 2), dtype=torch.long).numpy(), None
        forward, fs = self._direction(source, target, diffusion_dim)
        reverse, rs = self._direction(target, source, diffusion_dim)
        source_ids = torch.arange(len(source), device=source.device)
        mutual = reverse[forward] == source_ids
        pairs = torch.stack((source_ids[mutual], forward[mutual]), dim=1)
        stats = None if fs is None else {'source': fs.mean(0).tolist(), 'target': rs.mean(0).tolist()}
        return pairs.cpu().numpy(), stats
