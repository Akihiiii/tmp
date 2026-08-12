#!/usr/bin/env python3
"""Test cross-layer retriever with loaded model."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

print("Testing cross-layer retriever...")
print("=" * 80)

model_path = "/media/M21TB/Xuan/models/models/colqwen3"

# Test cross-layer retriever only
print("\nLoading CrossLayerColQwen3Retriever")
try:
    from hica.retrievers.cross_layer_retriever import CrossLayerColQwen3Retriever

    retriever = CrossLayerColQwen3Retriever(
        pretrained_model_name_or_path=model_path,
        device="auto",
        compressed_tokens=128,
        middle_layer_index=15,
        num_starts=3,  # Reduce for faster testing
    )
    print("✓ Cross-layer retriever loaded successfully")
except Exception as e:
    print(f"✗ Failed to load retriever: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test forward pass with queries
print("\nTesting query forward pass...")
try:
    queries = ["test query 1", "test query 2"]
    query_embeddings = retriever.forward_queries(queries, batch_size=2)

    assert len(query_embeddings) == 2, f"Expected 2 query embeddings, got {len(query_embeddings)}"
    print(f"✓ Query embeddings: {len(query_embeddings)} queries")
    print(f"  Query 0: {query_embeddings[0].shape}")
    print(f"  Query 1: {query_embeddings[1].shape}")

except Exception as e:
    print(f"✗ Query forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test forward pass with passages
print("\nTesting passage forward pass with compression...")
try:
    # Create test images
    test_images = [
        Image.new('RGB', (224, 224), color='white'),
        Image.new('RGB', (224, 224), color='black'),
    ]

    passage_embeddings = retriever.forward_passages(test_images, batch_size=2)

    assert len(passage_embeddings) == 2, f"Expected 2 passage embeddings, got {len(passage_embeddings)}"
    print(f"✓ Passage embeddings: {len(passage_embeddings)} passages")
    print(f"  Passage 0: {passage_embeddings[0].shape}")
    print(f"  Passage 1: {passage_embeddings[1].shape}")

    # Check compression stats
    if retriever.last_compression_summary:
        print(f"\nCompression stats:")
        for key, value in retriever.last_compression_summary.items():
            print(f"  {key}: {value}")

except Exception as e:
    print(f"✗ Passage forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test scoring
print("\nTesting MaxSim scoring...")
try:
    scores = retriever.get_scores(query_embeddings, passage_embeddings)

    assert scores.shape == (2, 2), f"Expected scores shape (2, 2), got {scores.shape}"
    print(f"✓ Scores shape: {scores.shape}")
    print(f"  Score matrix:\n{scores}")

except Exception as e:
    print(f"✗ Scoring failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ All cross-layer retriever tests passed!")
print("=" * 80)
print("\nReady for ViDoRe V2 evaluation!")
