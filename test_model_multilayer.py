#!/usr/bin/env python3
"""Test model multi-layer output functionality."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

print("Testing multi-layer output on ColQwen3 model...")
print("=" * 80)

# Import model
from colpali_engine.models import ColQwen3, ColQwen3Processor

model_path = "/media/M21TB/Xuan/models/models/colqwen3"
print(f"\nLoading model from: {model_path}")

# Load model and processor
try:
    model = ColQwen3.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    processor = ColQwen3Processor.from_pretrained(model_path)
    print("✓ Model and processor loaded successfully")
except Exception as e:
    print(f"✗ Failed to load model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test backward compatibility (single layer)
print("\n" + "=" * 80)
print("Test 1: Backward compatibility (single layer)")
print("=" * 80)

try:
    # Create dummy input
    dummy_text = ["test query"]
    inputs = processor.process_queries(dummy_text)
    inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}

    with torch.no_grad():
        output = model(**inputs)

    # Check output type
    assert isinstance(output, torch.Tensor), f"Expected Tensor, got {type(output)}"
    print(f"✓ Single-layer output shape: {output.shape}")
    print(f"✓ Output dtype: {output.dtype}")
except Exception as e:
    print(f"✗ Single-layer test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test multi-layer output
print("\n" + "=" * 80)
print("Test 2: Multi-layer output")
print("=" * 80)

try:
    with torch.no_grad():
        multi_output = model(**inputs, output_layers=[-1, 15])

    # Check output type
    from colpali_engine.models.qwen3.colqwen3.modeling_outputs import MultiLayerEmbeddings
    assert isinstance(multi_output, MultiLayerEmbeddings), f"Expected MultiLayerEmbeddings, got {type(multi_output)}"

    print(f"✓ Multi-layer output contains {len(multi_output)} layers")
    print(f"✓ Layer indices: {multi_output.layer_indices}")

    # Check each layer
    for i, emb in enumerate(multi_output.embeddings):
        print(f"  Layer {multi_output.layer_indices[i]}: shape {emb.shape}, dtype {emb.dtype}")

    # Test convenience methods
    final_layer = multi_output.get_final_layer()
    middle_layer = multi_output.get_middle_layer(0)

    print(f"✓ Final layer shape: {final_layer.shape}")
    print(f"✓ Middle layer shape: {middle_layer.shape}")

    # Check normalization
    assert torch.allclose(final_layer.norm(dim=-1), torch.ones(final_layer.shape[0], device=final_layer.device), atol=1e-3), \
        "Final layer not normalized"
    assert torch.allclose(middle_layer.norm(dim=-1), torch.ones(middle_layer.shape[0], device=middle_layer.device), atol=1e-3), \
        "Middle layer not normalized"

    print("✓ All layers properly normalized")

except Exception as e:
    print(f"✗ Multi-layer test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test with image
print("\n" + "=" * 80)
print("Test 3: Multi-layer output with image")
print("=" * 80)

try:
    # Create a simple test image
    test_image = Image.new('RGB', (224, 224), color='white')

    # Process image
    image_inputs = processor.process_images([test_image])
    image_inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in image_inputs.items()}

    with torch.no_grad():
        image_output = model(**image_inputs, output_layers=[-1, 15])

    assert isinstance(image_output, MultiLayerEmbeddings), f"Expected MultiLayerEmbeddings, got {type(image_output)}"

    print(f"✓ Image multi-layer output contains {len(image_output)} layers")

    # Check each layer
    for i, emb in enumerate(image_output.embeddings):
        print(f"  Layer {image_output.layer_indices[i]}: shape {emb.shape}")

    # Extract per-page features (simplified)
    attention_mask = image_inputs["attention_mask"][0]
    valid_mask = attention_mask.bool()

    final_tokens = image_output.get_final_layer()[0][valid_mask]
    middle_tokens = image_output.get_middle_layer(0)[0][valid_mask]

    print(f"✓ Valid tokens: {final_tokens.shape[0]}")
    print(f"✓ Final layer tokens: {final_tokens.shape}")
    print(f"✓ Middle layer tokens: {middle_tokens.shape}")

except Exception as e:
    print(f"✗ Image test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ All model tests passed!")
print("=" * 80)
print("\nModel is ready for cross-layer compression evaluation.")
