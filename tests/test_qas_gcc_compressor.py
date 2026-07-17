import torch

from colpali_engine.compression.token_pooling import QASGCCCompressor
from colpali_engine.compression.token_pooling.qas_gcc_token_pooling import (
    compute_hard_hit_attribution,
    hit_entropy_loss,
)
from colpali_engine.trainer.qas_gcc_torch_training import QASGCCTorchTraining


def test_qas_gcc_returns_fixed_k_and_gradients():
    page_embeds = torch.randn(10, 16, dtype=torch.float32, requires_grad=True)
    compressor = QASGCCCompressor(num_clusters=8, assignment_tau=0.07)

    compressed, aux = compressor(page_embeds, return_aux=True)
    assert compressed.shape == (8, 16)
    assert aux['P'].shape == (10, 8)
    assert aux['cluster_id'].shape == (10,)
    assert aux['pmax'].shape == (10,)
    assert aux['norm_entropy'].shape == (10,)
    assert aux['centers'].shape == (8, 16)
    assert aux['valid_mask'].shape == (8,)
    assert aux['P'].requires_grad
    assert aux['pmax'].requires_grad
    assert aux['norm_entropy'].requires_grad
    assert not aux['centers'].requires_grad
    assert not aux['cluster_id'].requires_grad

    loss = compressed.to(torch.float32).sum() + aux['norm_entropy'].sum() + aux['pmax'].sum()
    loss.backward()
    assert page_embeds.grad is not None
    assert torch.isfinite(page_embeds.grad).all()


def test_qas_gcc_handles_num_tokens_smaller_than_k_without_nan():
    page_embeds = torch.randn(3, 12, dtype=torch.float32)
    compressor = QASGCCCompressor(num_clusters=8, assignment_tau=0.07)

    compressed, aux = compressor(page_embeds, return_aux=True)
    assert compressed.shape == (8, 12)
    assert torch.isfinite(compressed).all()
    assert torch.isfinite(aux['centers']).all()
    assert aux['num_effective_clusters'].item() == 3


def test_hit_attribution_and_entropy_loss_are_well_formed():
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    page = torch.tensor([[1.0, 0.0], [0.1, 0.9], [0.0, 1.0]], dtype=torch.float32)
    attribution = compute_hard_hit_attribution(query, page)
    entropy = torch.tensor([0.1, 0.4, 0.3], dtype=torch.float32, requires_grad=True)

    loss = hit_entropy_loss(entropy, attribution, margin=0.2)
    loss.backward()

    assert attribution.shape == (3,)
    assert attribution.sum().item() >= 1.0
    assert entropy.grad is not None



def test_retrieval_scores_ignore_padded_doc_tokens():
    dummy = type('DummyTrainer', (), {'device': torch.device('cpu')})()
    queries = [torch.tensor([[1.0, 0.0]], dtype=torch.float32)]
    docs = [
        torch.tensor([[-1.0, 0.0]], dtype=torch.float32),
        torch.tensor([[0.5, 0.0], [0.25, 0.0]], dtype=torch.float32),
    ]

    scores = QASGCCTorchTraining._compute_retrieval_scores(dummy, queries, docs)
    assert scores.shape == (1, 2)
    assert torch.allclose(scores[0, 0], torch.tensor(-1.0))
    assert torch.allclose(scores[0, 1], torch.tensor(0.5))
