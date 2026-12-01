"""Fix a checkpoint whose tensor names all start with 'state_dict.'.

Real bug from this build: the community fp16 mirror of sd-v1-5-inpainting was converted
from the original .ckpt (a pickled {"state_dict": {...}} dict) by flattening the outer
dict into the key names. ComfyUI identifies a model by key names such as
'model.diffusion_model.input_blocks.0.0.weight', so it failed with
"Could not detect model type". Stripping the prefix fixes it; the weights are unchanged.

python scripts/fix_checkpoint_keys.py IN.safetensors OUT.safetensors
"""
import sys

from safetensors.torch import load_file, save_file


def main(src, dst, prefix="state_dict."):
    sd = load_file(src)
    fixed = {(k[len(prefix):] if k.startswith(prefix) else k): v.contiguous() for k, v in sd.items()}
    n = sum(k.startswith(prefix) for k in sd)
    save_file(fixed, dst)
    unet_in = fixed.get("model.diffusion_model.input_blocks.0.0.weight")
    print(f"renamed {n}/{len(sd)} keys -> {dst}")
    if unet_in is not None:
        print("UNet input conv:", tuple(unet_in.shape), "(9 in-channels = inpainting model)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
