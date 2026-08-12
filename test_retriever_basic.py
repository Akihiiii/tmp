#!/usr/bin/env python3
"""Test retriever loading."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("Testing retriever loading...")
print("=" * 80)

# Test original retriever first
print("\nTest 1: Loading original GMMColQwen3Retriever")
try:
    from hica.retrievers.colqwen_gmm_retriever import GMMColQwen3Retriever

    model_path = "/media/M21TB/Xuan/models/models/colqwen3"
    retriever = GMMColQwen3Retriever(
        pretrained_model_name_or_path=model_path,
        device="auto",
        compressed_tokens=128,
    )
    print("✓ Original retriever loaded successfully")

except Exception as e:
    print(f"✗ Original retriever failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test cross-layer retriever
print("\nTest 2: Loading CrossLayerColQwen3Retriever")
try:
    from hica.retrievers.cross_layer_retriever import CrossLayerColQwen3Retriever

    retriever = CrossLayerColQwen3Retriever(
        pretrained_model_name_or_path=model_path,
        device="auto",
        compressed_tokens=128,
        middle_layer_index=15,
    )
    print("✓ Cross-layer retriever loaded successfully")

except Exception as e:
    print(f"✗ Cross-layer retriever failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ All retriever tests passed!")
print("=" * 80)
