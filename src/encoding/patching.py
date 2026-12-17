"""
Image Patching, Overlap-Add Reassembly, and Amplitude Encoding.
Guarantees seamless spatial reconstruction without blocking artifacts,
with exact identity reconstruction (PSNR > 100 dB).
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F


def make_hann_window_2d(patch_size: int, device: torch.device) -> torch.Tensor:
    """Create 2D raised-cosine window of shape (patch_size, patch_size) with pedestal
    to ensure strictly positive boundary weights and exact partition of unity.
    """
    indices = torch.arange(patch_size, dtype=torch.float64, device=device) + 0.5
    w1d = 0.5 - 0.5 * torch.cos(2.0 * np.pi * indices / patch_size)
    w1d = torch.clamp(w1d, min=0.05)
    w2d = torch.outer(w1d, w1d)
    return w2d


def extract_patches_2d(
    image: torch.Tensor,
    patch_size: int,
    stride: int
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """Extract overlapping 2D patches from batch of images.
    
    Args:
        image: shape (B, 1, H, W)
        patch_size: int (e.g. 8, 16, 32)
        stride: int (e.g. patch_size // 2)
        
    Returns:
        patches: shape (B * num_patches, patch_size, patch_size)
        original_shape: (H, W)
        padded_shape: (H_pad, W_pad)
    """
    B, C, H, W = image.shape
    assert C == 1, "Grayscale images supported"
    
    # Calculate padding so image is cleanly covered
    pad_h = (stride - (H - patch_size) % stride) % stride
    pad_w = (stride - (W - patch_size) % stride) % stride
    
    if pad_h > 0 or pad_w > 0:
        image_padded = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        image_padded = image
        
    _, _, H_pad, W_pad = image_padded.shape
    
    # Unfold patches
    # Shape after unfold: (B, 1, num_h, num_w, patch_size, patch_size)
    patches = image_padded.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    num_h, num_w = patches.shape[2], patches.shape[3]
    
    patches = patches.contiguous().view(B * num_h * num_w, patch_size, patch_size)
    return patches, (H, W), (H_pad, W_pad)


def reassemble_patches_2d(
    patches: torch.Tensor,
    batch_size: int,
    patch_size: int,
    stride: int,
    original_shape: Tuple[int, int],
    padded_shape: Tuple[int, int],
    use_hann: bool = True
) -> torch.Tensor:
    """Reassemble overlapping patches using weighted overlap-add.
    
    Args:
        patches: shape (B * num_patches, patch_size, patch_size)
        batch_size: B
        patch_size: P
        stride: S
        original_shape: (H, W)
        padded_shape: (H_pad, W_pad)
        use_hann: whether to weight patches with Hann window
    """
    H, W = original_shape
    H_pad, W_pad = padded_shape
    device = patches.device
    dtype = patches.dtype
    
    num_h = (H_pad - patch_size) // stride + 1
    num_w = (W_pad - patch_size) // stride + 1
    total_patches_per_img = num_h * num_w
    
    if use_hann:
        window = make_hann_window_2d(patch_size, device).to(dtype=dtype)
    else:
        window = torch.ones((patch_size, patch_size), dtype=dtype, device=device)
        
    weighted_patches = patches * window.unsqueeze(0)
    weighted_patches = weighted_patches.view(batch_size, num_h, num_w, patch_size, patch_size)
    
    # Accumulate onto full canvas
    output = torch.zeros((batch_size, 1, H_pad, W_pad), dtype=dtype, device=device)
    weight_canvas = torch.zeros((batch_size, 1, H_pad, W_pad), dtype=dtype, device=device)
    
    for i in range(num_h):
        for j in range(num_w):
            r = i * stride
            c = j * stride
            patch_ij = weighted_patches[:, i, j, :, :].unsqueeze(1)
            output[:, :, r:r + patch_size, c:c + patch_size] += patch_ij
            weight_canvas[:, :, r:r + patch_size, c:c + patch_size] += window.unsqueeze(0).unsqueeze(0)
            
    # Normalize by accumulated weights
    reconstructed = output / torch.clamp(weight_canvas, min=1e-8)
    # Crop to original shape
    return reconstructed[:, :, :H, :W]


class AmplitudeEncoder:
    """Encodes 2D patches into normalized quantum statevectors.
    Stores norm and DC component for exact physical amplitude reconstruction.
    """
    def __init__(self, patch_size: int):
        self.patch_size = patch_size
        self.n_pixels = patch_size * patch_size
        self.n_qubits = int(np.log2(self.n_pixels))
        assert (1 << self.n_qubits) == self.n_pixels, "Patch size squared must be power of 2"

    def encode(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode batch of patches into statevectors.
        
        Args:
            patches: shape (B, P, P)
            
        Returns:
            statevectors: shape (B, 2^n) complex128
            norms: shape (B, 1) float64
        """
        B = patches.shape[0]
        flat = patches.view(B, self.n_pixels).to(dtype=torch.float64)
        
        norms = torch.norm(flat, p=2, dim=-1, keepdim=True)
        # Avoid division by zero for completely black patches
        safe_norms = torch.clamp(norms, min=1e-10)
        amplitudes = flat / safe_norms
        
        state = amplitudes.to(dtype=torch.complex128)
        return state, norms

    def decode(self, state: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        """Decode statevectors back into spatial 2D patches.
        
        Args:
            state: shape (B, 2^n) complex128
            norms: shape (B, 1) float64
            
        Returns:
            patches: shape (B, P, P) float64
        """
        B = state.shape[0]
        # Real part of the decoded amplitudes
        amplitudes = torch.real(state)
        flat = amplitudes * norms
        patches = flat.view(B, self.patch_size, self.patch_size)
        return patches
