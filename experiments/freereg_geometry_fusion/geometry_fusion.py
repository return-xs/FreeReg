"""Training-free fusion of frozen diffusion and supported geometry distances."""
import torch
from torch import nn


class GeometryAwareFusion(nn.Module):
    """Compute exact mutual neighbors over the masked candidate sets.

    Descriptors are already normalized and multiplied by the original branch
    weights. Both-valid costs use the original concatenated squared L2.
    Blocks bound memory; all candidates compete and ties go to the first index.
    """

    def __init__(self, block_size=256):
        super().__init__()
        if block_size < 1:
            raise ValueError('block size must be positive')
        self.block_size = block_size

    @staticmethod
    def branch_costs(a, b, diffusion_dim):
        square = (a[:, None] - b[None, :]).square()
        return square.sum(dim=2), square[:, :, :diffusion_dim].sum(dim=2)

    @staticmethod
    def _keep_better(best, index, incoming, incoming_index):
        better = incoming < best
        index.copy_(torch.where(better, incoming_index, index))
        best.copy_(torch.minimum(best, incoming))

    @torch.no_grad()
    def forward(self, src, dst, src_geo_valid, dst_geo_valid, diffusion_dim,
                geometry_weight_squared=0.25, diffusion_weight_squared=0.25):
        n, m = len(src), len(dst)
        if src_geo_valid.shape != (n,) or dst_geo_valid.shape != (m,):
            raise ValueError('geometry validity must index the supplied candidates')
        if (src_geo_valid.dtype != torch.bool and not src_geo_valid.is_floating_point()) or dst_geo_valid.dtype != torch.bool:
            raise ValueError('geometry support must be boolean, or fractional on the source')
        soft = src_geo_valid.dtype != torch.bool
        if not n or not m:
            empty = torch.empty(0, dtype=torch.long).numpy()
            return empty, empty.copy()
        if diffusion_weight_squared <= 0 or not 0 < diffusion_dim < src.shape[1]:
            raise ValueError('fusion requires nonempty diffusion and geometry branches')

        renormalize = 1 + geometry_weight_squared / diffusion_weight_squared
        src_best, dst_best = src.new_full((n,), float('inf')), dst.new_full((m,), float('inf'))
        src_nn = torch.zeros(n, device=src.device, dtype=torch.long)
        dst_nn = torch.zeros(m, device=dst.device, dtype=torch.long)
        size = self.block_size
        for i in range(0, n, size):
            si = slice(i, i + size)
            a = src[si]
            for j in range(0, m, size):
                sj = slice(j, j + size)
                b = dst[sj]
                shared = src_geo_valid[si, None] * dst_geo_valid[None, sj]
                cost, diffusion = self.branch_costs(a, b, diffusion_dim)
                diffusion = diffusion * renormalize
                if soft:
                    # Blend endpoints of the same cost: preserve unit support exactly.
                    mixed = torch.lerp(diffusion, cost, shared.to(dtype=cost.dtype))
                    cost = torch.where(shared == 1, cost, torch.where(shared == 0, diffusion, mixed))
                else:
                    cost = torch.where(shared, cost, diffusion)
                values, indices = cost.min(dim=1)
                self._keep_better(src_best[si], src_nn[si], values, indices + j)
                values, indices = cost.min(dim=0)
                self._keep_better(dst_best[sj], dst_nn[sj], values, indices + i)
        src_ids = torch.arange(n, device=src.device)
        mutual = dst_nn[src_nn] == src_ids
        return src_ids[mutual].cpu().numpy(), src_nn[mutual].cpu().numpy()
