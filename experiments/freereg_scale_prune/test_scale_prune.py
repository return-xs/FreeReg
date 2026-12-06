"""Unit checks for the scale-consistency pruning module."""
import numpy as np

from .scale_prune import prune_edges


def test_known_scale_and_outliers():
    rng = np.random.RandomState(0)
    q = rng.normal(size=(60, 3))
    p = 2.5 * q + np.array([0.3, -0.2, 0.1])
    edges = np.stack([np.arange(60), np.arange(60)], 1)
    keep, scale, stats = prune_edges(edges, q, p)
    assert stats['fallback'] is None
    assert abs(scale - 2.5) < 0.05, scale
    assert len(keep) == 60


def test_outliers_removed():
    rng = np.random.RandomState(1)
    q = rng.normal(size=(40, 3))
    p = 1.7 * q
    edges = np.stack([np.arange(40), np.arange(40)], 1)
    # corrupt eight edges
    p2 = p.copy()
    p2[:8] = rng.normal(scale=10.0, size=(8, 3))
    q2 = q.copy()
    q2[:8] = rng.normal(scale=10.0, size=(8, 3))
    keep, scale, stats = prune_edges(edges, q2, p2)
    assert stats['fallback'] is None
    assert abs(scale - 1.7) < 0.1, scale
    assert len(keep) <= 34, len(keep)


def test_fallback_short():
    edges = np.array([[0, 0], [1, 1]])
    keep, scale, stats = prune_edges(edges, np.zeros((2, 3)), np.zeros((2, 3)))
    assert stats['fallback'] == 'too_few_edges'
    assert np.array_equal(keep, edges) and scale == 1.0


def test_deterministic():
    rng = np.random.RandomState(2)
    q = rng.normal(size=(50, 3))
    p = 1.2 * q
    edges = np.stack([np.arange(50), np.arange(50)], 1)
    a = prune_edges(edges, q, p, seed=7)
    b = prune_edges(edges, q, p, seed=7)
    assert a[0].tolist() == b[0].tolist() and a[1] == b[1]
