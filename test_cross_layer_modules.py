#!/usr/bin/env python3
"""Test cross-layer compression modules."""

import sys
from pathlib import Path

# Add project to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

print("Testing cross-layer compression modules...")
print("=" * 80)

# Test 1: Import modules
print("\n1. Testing imports...")
try:
    from colpali_engine.compression import (
        CrossLayerRoutingSpace,
        CrossLayerTokenPooler,
        MultiStartGMMClusterer,
        extract_token_positions,
        compute_self_consistent_confidence,
    )
    print("✓ All compression modules imported successfully")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

try:
    from colpali_engine.models.qwen3.colqwen3.modeling_outputs import MultiLayerEmbeddings
    print("✓ MultiLayerEmbeddings imported successfully")
except Exception as e:
    print(f"✗ MultiLayerEmbeddings import failed: {e}")
    sys.exit(1)

try:
    from hica.retrievers.cross_layer_retriever import CrossLayerColQwen3Retriever
    print("✓ CrossLayerColQwen3Retriever imported successfully")
except Exception as e:
    print(f"✗ CrossLayerColQwen3Retriever import failed: {e}")
    sys.exit(1)

# Test 2: Test routing space construction
print("\n2. Testing routing space construction...")
try:
    routing_space = CrossLayerRoutingSpace(
        lambda_x=1.0,
        lambda_s=1.0,
        lambda_p=0.5,
        position_dim=64,
    )

    # Create dummy features
    N, dim = 100, 320
    final_features = torch.randn(N, dim)
    middle_features = torch.randn(N, dim)
    positions = torch.rand(N, 2)

    # Build routing features
    routing_features = routing_space.build_routing_features(
        final_layer_features=final_features,
        middle_layer_features=middle_features,
        positions=positions,
    )

    expected_dim = dim + dim + 64  # final + middle + position
    assert routing_features.shape == (N, expected_dim), f"Expected shape ({N}, {expected_dim}), got {routing_features.shape}"
    assert torch.allclose(routing_features.norm(dim=-1), torch.ones(N), atol=1e-5), "Routing features not normalized"

    print(f"✓ Routing features shape: {routing_features.shape}")
    print(f"✓ Routing features normalized: {routing_features.norm(dim=-1).mean():.6f}")
except Exception as e:
    print(f"✗ Routing space test failed: {e}")
    sys.exit(1)

# Test 3: Test multi-start GMM clustering
print("\n3. Testing multi-start GMM clustering...")
try:
    clusterer = MultiStartGMMClusterer(num_starts=3)
    features = torch.randn(100, 320)

    result = clusterer.cluster(features, n_clusters=16, soft_temperature=0.2)

    assert len(result.assignments) == 3, f"Expected 3 assignments, got {len(result.assignments)}"
    assert result.stability.shape == (100,), f"Expected stability shape (100,), got {result.stability.shape}"
    assert result.final_assignment.shape == (100,), f"Expected final_assignment shape (100,), got {result.final_assignment.shape}"
    assert (result.stability >= 0).all() and (result.stability <= 1).all(), "Stability scores out of [0, 1] range"

    print(f"✓ Multi-start GMM: {result.stability.mean():.4f} avg stability")
    print(f"✓ Final assignment: {result.final_assignment[:5]}")
except Exception as e:
    print(f"✗ Multi-start GMM test failed: {e}")
    sys.exit(1)

# Test 4: Test confidence computation
print("\n4. Testing confidence computation...")
try:
    # Create dummy soft probs
    N, K = 100, 16
    soft_probs = [torch.softmax(torch.randn(N, K), dim=-1) for _ in range(3)]
    stability = torch.rand(N)

    confidence = compute_self_consistent_confidence(
        soft_probs=soft_probs,
        stability=stability,
        alpha=1.0,
        beta=1.0,
        gamma=1.0,
    )

    assert confidence.shape == (N,), f"Expected confidence shape ({N},), got {confidence.shape}"
    assert (confidence >= 0).all(), "Negative confidence values"

    print(f"✓ Confidence computed: mean={confidence.mean():.4f}, min={confidence.min():.4f}, max={confidence.max():.4f}")
except Exception as e:
    print(f"✗ Confidence computation test failed: {e}")
    sys.exit(1)

# Test 5: Test position extraction
print("\n5. Testing position extraction...")
try:
    # Single image
    image_grid_thw = torch.tensor([1, 8, 12])  # t=1, h=8, w=12
    positions = extract_token_positions(image_grid_thw)

    expected_tokens = 8 * 12
    assert len(positions) == 1, f"Expected 1 position tensor, got {len(positions)}"
    assert positions[0].shape == (expected_tokens, 2), f"Expected shape ({expected_tokens}, 2), got {positions[0].shape}"

    print(f"✓ Position extraction: shape {positions[0].shape}")
    print(f"✓ Position range: u=[{positions[0][:, 0].min():.3f}, {positions[0][:, 0].max():.3f}], v=[{positions[0][:, 1].min():.3f}, {positions[0][:, 1].max():.3f}]")
except Exception as e:
    print(f"✗ Position extraction test failed: {e}")
    sys.exit(1)

# Test 6: Test token pooler
print("\n6. Testing cross-layer token pooler...")
try:
    pooler = CrossLayerTokenPooler(
        lambda_x=1.0,
        lambda_s=1.0,
        lambda_p=0.5,
        num_starts=3,
    )

    # Create dummy page features
    page_features_list = [
        {
            'final_layer': torch.randn(100, 320),
            'middle_layer': torch.randn(100, 320),
            'positions': torch.rand(100, 2),
        }
        for _ in range(2)
    ]

    result = pooler.pool_embeddings(
        page_features_list,
        n_components=32,
    )

    assert len(result.pooled_embeddings) == 2, f"Expected 2 pooled embeddings, got {len(result.pooled_embeddings)}"
    assert result.pooled_embeddings[0].shape == (32, 320), f"Expected shape (32, 320), got {result.pooled_embeddings[0].shape}"
    assert len(result.stats) == 2, f"Expected 2 stats, got {len(result.stats)}"

    print(f"✓ Pooled embeddings: {result.pooled_embeddings[0].shape}")
    print(f"✓ Stats keys: {list(result.stats[0].keys())}")
except Exception as e:
    print(f"✗ Token pooler test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ All tests passed!")
print("=" * 80)
