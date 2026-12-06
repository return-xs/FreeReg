"""Local scaling of the original FreeReg squared feature distances."""
import torch


@torch.no_grad()
def local_scaled_mutual(source, target, distance, *, block_size=500, k=10):
    """Return two arrays indexing the masked source and target features.

    Keep FreeReg's distance arithmetic and only materialize an N x M score
    matrix, never an N x M x C feature-difference tensor. `distance` computes
    squared L2 for one tile, using the original FreeReg routine in production.
    """
    if k < 1 or block_size < 1:
        raise ValueError('k and block_size must be positive')
    n, m = source.shape[0], target.shape[0]
    if not n or not m:
        empty = torch.empty(0, dtype=torch.long).numpy()
        return empty, empty.copy()

    costs = source.new_empty((n, m))
    for i in range(0, n, block_size):
        for j in range(0, m, block_size):
            costs[i:i+block_size, j:j+block_size] = distance(
                source[i:i+block_size], target[j:j+block_size])
    row_mean = costs.topk(min(k, m), dim=1, largest=False).values.mean(dim=1)
    col_mean = costs.topk(min(k, n), dim=0, largest=False).values.mean(dim=0)
    costs.sub_(0.5 * (row_mean[:, None] + col_mean[None, :]))

    # argmin picks the lowest index on ties, as in FreeReg. Emit source order.
    forward = costs.argmin(dim=1)
    reverse = costs.argmin(dim=0)
    source_ids = torch.arange(n, device=costs.device)
    mutual = reverse[forward] == source_ids
    return source_ids[mutual].cpu().numpy(), forward[mutual].cpu().numpy()
