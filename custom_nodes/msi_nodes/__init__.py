"""A small custom ComfyUI node: "Grow & Feather Mask (MSI)".

Why it exists: our floor mask has a hard edge. If the diffusion model repaints exactly
inside that edge, you get a visible seam. Growing the mask a few pixels lets the model
blend across the boundary, and feathering (blurring the edge) makes the final mix soft.

How ComfyUI finds a custom node:
  * ComfyUI imports every package in ComfyUI/custom_nodes/ at start-up.
  * It reads NODE_CLASS_MAPPINGS (internal name -> class) and
    NODE_DISPLAY_NAME_MAPPINGS (internal name -> label shown in the UI).
  * For each class it calls INPUT_TYPES() to build the node's inputs/widgets, reads
    RETURN_TYPES for its outputs, and calls the method named in FUNCTION when it runs.

Data formats in ComfyUI:
  IMAGE = torch float tensor [B, H, W, C], values 0..1 (channels LAST, unlike PyTorch's usual [B,C,H,W])
  MASK  = torch float tensor [B, H, W],    values 0..1
"""
import torch
import torch.nn.functional as F


def _gaussian_kernel1d(sigma: float, device) -> torch.Tensor:
    radius = max(1, int(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def grow_and_feather(mask: torch.Tensor, grow_px: int, feather_px: int) -> torch.Tensor:
    """Pure function (unit-tested without ComfyUI). mask: [B,H,W] or [H,W] in 0..1."""
    squeeze = mask.dim() == 2
    m = mask.unsqueeze(0) if squeeze else mask
    m = m.float().unsqueeze(1)                              # [B,1,H,W] for conv/pool ops
    if grow_px != 0:
        k = 2 * abs(grow_px) + 1
        if grow_px > 0:   # dilation = max-pool
            m = F.max_pool2d(m, k, stride=1, padding=abs(grow_px))
        else:             # erosion = -maxpool(-x)
            m = -F.max_pool2d(-m, k, stride=1, padding=abs(grow_px))
    if feather_px > 0:   # separable Gaussian blur: blur rows, then columns
        g = _gaussian_kernel1d(feather_px / 2.0, m.device)
        r = g.numel() // 2
        m = F.conv2d(F.pad(m, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
        m = F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    m = m.squeeze(1).clamp(0, 1)
    return m[0] if squeeze else m


class GrowFeatherMaskMSI:
    CATEGORY = "MSI/mask"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    DESCRIPTION = "Grow (or shrink, if negative) a mask by N pixels, then feather its edge."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "grow_px": ("INT", {"default": 6, "min": -64, "max": 64, "step": 1}),
                "feather_px": ("INT", {"default": 8, "min": 0, "max": 64, "step": 1}),
            }
        }

    def run(self, mask, grow_px, feather_px):
        return (grow_and_feather(mask, int(grow_px), int(feather_px)),)  # outputs are tuples


NODE_CLASS_MAPPINGS = {"GrowFeatherMaskMSI": GrowFeatherMaskMSI}
NODE_DISPLAY_NAME_MAPPINGS = {"GrowFeatherMaskMSI": "Grow & Feather Mask (MSI)"}
