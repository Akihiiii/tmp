import torch

from colpali_engine.compression.token_pooling import GMMCosineSoftTokenPooler


def test_gmm_cosine_soft_returns_fixed_outputs_and_stats():
    x = torch.randn(32, 16, dtype=torch.float32)
    pooler = GMMCosineSoftTokenPooler()

    output = pooler.pool_embeddings(
        [x],
        n_components=8,
        return_dict=True,
        soft_temperature=0.2,
        aggregation_weight_mode='pmax',
    )

    pooled = output.pooled_embeddings[0]
    stats = output.stats[0]
    assert pooled.shape == (8, 16)
    assert torch.isfinite(pooled).all()
    assert torch.allclose(torch.norm(pooled.float(), dim=-1), torch.ones(8), atol=1e-4)
    assert stats['assignment_method'] == 'gmm_cosine_soft'
    assert stats['center_method'] == 'gmm'
    assert 0.0 <= stats['min_pmax'] <= stats['mean_pmax'] <= stats['max_pmax'] <= 1.0


def test_gmm_cosine_soft_handles_short_pages():
    x = torch.randn(3, 12, dtype=torch.float32)
    pooler = GMMCosineSoftTokenPooler()

    output = pooler.pool_embeddings([x], n_components=8, return_dict=True)
    pooled = output.pooled_embeddings[0]

    assert pooled.shape == (3, 12)
    assert torch.isfinite(pooled).all()
