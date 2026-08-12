"""Cross-layer routing space construction for training-free compression."""
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


class CrossLayerRoutingSpace:
    """
    Construct hybrid routing space for training-free compression.

    Routing feature: r_i = [λ_x * x̂_i; λ_s * ŝ_i; λ_p * φ(u_i, v_i)]

    Where:
        - x̂_i: final layer retrieval features (normalized)
        - ŝ_i: middle layer structural features (normalized)
        - φ(u_i, v_i): 2D positional encoding
        - λ_x, λ_s, λ_p: fixed hyperparameters
    """

    def __init__(
        self,
        lambda_x: float = 1.0,
        lambda_s: float = 1.0,
        lambda_p: float = 0.5,
        position_dim: int = 64,
        position_encoding: str = "sinusoidal",
    ):
        """
        Args:
            lambda_x: Weight for final layer semantic features
            lambda_s: Weight for middle layer structural features
            lambda_p: Weight for positional encoding
            position_dim: Dimension of positional encoding
            position_encoding: Type of position encoding ("sinusoidal" or "learned")
        """
        self.lambda_x = lambda_x
        self.lambda_s = lambda_s
        self.lambda_p = lambda_p
        self.position_dim = position_dim
        self.position_encoding = position_encoding

    def build_routing_features(
        self,
        final_layer_features: torch.Tensor,
        middle_layer_features: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Build routing features r_i.

        Args:
            final_layer_features: (N, dim_x) - Final layer features
            middle_layer_features: (N, dim_s) - Middle layer features (optional)
            positions: (N, 2) - Normalized 2D coordinates (u, v) in [0, 1] (optional)

        Returns:
            r: (N, routing_dim) - Normalized routing features
        """
        components = []

        # Final layer semantic features
        x_hat = F.normalize(final_layer_features, dim=-1)
        components.append(self.lambda_x * x_hat)

        # Middle layer structural features (if provided)
        if middle_layer_features is not None:
            s_hat = F.normalize(middle_layer_features, dim=-1)
            components.append(self.lambda_s * s_hat)

        # Positional encoding (if provided)
        if positions is not None:
            pos_enc = self._encode_positions(positions)
            components.append(self.lambda_p * pos_enc)

        # Concatenate all components
        r = torch.cat(components, dim=-1)

        # Normalize the final routing vector
        r = F.normalize(r, dim=-1)

        return r

    def _encode_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Encode 2D positions.

        Args:
            positions: (N, 2) - Normalized coordinates (u, v) in [0, 1]

        Returns:
            pos_enc: (N, position_dim) - Positional encoding
        """
        if self.position_encoding == "sinusoidal":
            return self._sinusoidal_encode(positions)
        else:
            raise NotImplementedError(f"Position encoding '{self.position_encoding}' not implemented")

    def _sinusoidal_encode(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Sinusoidal positional encoding for 2D coordinates.

        Args:
            positions: (N, 2) - (u, v) normalized coordinates

        Returns:
            encoding: (N, position_dim)
        """
        N = positions.shape[0]
        device = positions.device

        # Split u and v
        u = positions[:, 0:1]  # (N, 1)
        v = positions[:, 1:2]  # (N, 1)

        # Generate frequency bands
        dim_per_axis = self.position_dim // 4  # Split evenly between sin/cos for each axis
        freq_bands = torch.pow(2.0, torch.arange(dim_per_axis, dtype=torch.float32, device=device))

        # Encode u
        u_encodings = []
        for freq in freq_bands:
            u_encodings.append(torch.sin(u * freq * math.pi))
            u_encodings.append(torch.cos(u * freq * math.pi))
        u_enc = torch.cat(u_encodings, dim=-1)  # (N, dim_per_axis * 2)

        # Encode v
        v_encodings = []
        for freq in freq_bands:
            v_encodings.append(torch.sin(v * freq * math.pi))
            v_encodings.append(torch.cos(v * freq * math.pi))
        v_enc = torch.cat(v_encodings, dim=-1)  # (N, dim_per_axis * 2)

        # Concatenate u and v encodings
        encoding = torch.cat([u_enc, v_enc], dim=-1)  # (N, position_dim)

        # Pad if necessary
        if encoding.shape[-1] < self.position_dim:
            pad_size = self.position_dim - encoding.shape[-1]
            encoding = F.pad(encoding, (0, pad_size))

        # Normalize so the position block has unit norm: the routing vector is
        # L2-normalized after concatenation, which is a uniform scale; the block
        # norm ratio then equals (lambda_x, lambda_s, lambda_p) exactly. Without
        # this, the effective lambda_p weight is lambda_p * ||pos_enc|| (opaque).
        encoding = F.normalize(encoding, dim=-1)

        return encoding

    def get_routing_dim(
        self,
        final_dim: int,
        middle_dim: Optional[int] = None,
        include_position: bool = True,
    ) -> int:
        """
        Calculate the dimensionality of routing features.

        Args:
            final_dim: Dimension of final layer features
            middle_dim: Dimension of middle layer features (None if not used)
            include_position: Whether positional encoding is included

        Returns:
            routing_dim: Dimension of routing features
        """
        dim = final_dim
        if middle_dim is not None:
            dim += middle_dim
        if include_position:
            dim += self.position_dim
        return dim


def extract_token_positions(
    image_grid_thw: torch.Tensor,
    batch_size: int = 1,
) -> list:
    """
    Extract 2D token positions from image_grid_thw.

    Args:
        image_grid_thw: (batch, 3) - [t, h, w] for each image
                       t: temporal (1 for images)
                       h: height in patches
                       w: width in patches
        batch_size: Number of images in batch

    Returns:
        positions: List of (N, 2) tensors, one per image in batch
    """
    positions = []

    # Handle single image vs batch
    if image_grid_thw.dim() == 1:
        # Single image: (3,) tensor
        h, w = image_grid_thw[1].item(), image_grid_thw[2].item()

        # Generate normalized grid coordinates
        u_coords = torch.arange(h, dtype=torch.float32) / max(h - 1, 1)
        v_coords = torch.arange(w, dtype=torch.float32) / max(w - 1, 1)

        # Create meshgrid
        u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing='ij')

        # Flatten and stack
        positions_tensor = torch.stack([u_grid.flatten(), v_grid.flatten()], dim=1)
        positions.append(positions_tensor)
    else:
        # Batch of images
        for i in range(batch_size):
            thw = image_grid_thw[i]
            h, w = thw[1].item(), thw[2].item()

            # Generate normalized grid coordinates
            u_coords = torch.arange(h, dtype=torch.float32) / max(h - 1, 1)
            v_coords = torch.arange(w, dtype=torch.float32) / max(w - 1, 1)

            # Create meshgrid
            u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing='ij')

            # Flatten and stack
            positions_tensor = torch.stack([u_grid.flatten(), v_grid.flatten()], dim=1)
            positions.append(positions_tensor)

    return positions
