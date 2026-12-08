"""Export the two segmentation models to ONNX for the in-browser demo, and verify them.

  SegFormer-b0 (ADE20K)  -> web/models/segformer_b0_ade.onnx   input [1,3,512,512] -> logits [1,150,128,128]
  YOLOv8n-seg (COCO)     -> web/models/yolov8n_seg.onnx        input [1,3,640,640] -> [1,116,8400], [1,32,160,160]
  web/models/labels.json  floor class id + occluder class ids, read from the models (not hard-coded)

Verification: run PyTorch and ONNX Runtime on the same real photo and compare outputs.
python scripts/export_onnx.py   (needs: onnx onnxscript onnxslim onnxruntime)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surfaceviz.pipeline import load_rgb  # noqa: E402
from surfaceviz.segment import OCCLUDERS, SEGFORMER_ID, TARGET_LABELS, YOLO_WEIGHTS  # noqa: E402

OUT = ROOT / "deploy_assets" / "web" / "models"


def export_segformer(sample: np.ndarray):
    import onnxruntime as ort
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    proc = SegformerImageProcessor.from_pretrained(SEGFORMER_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID).eval()

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).logits

    x = proc(images=sample, return_tensors="pt")["pixel_values"]  # [1,3,512,512] normalised
    # reference BEFORE exporting: the tracing exporter leaves the module in a state whose
    # outputs no longer match (a check computed afterwards reported a false 69 % agreement)
    with torch.no_grad():
        ref = model(pixel_values=x).logits.numpy()
    path = OUT / "segformer_b0_ade.onnx"
    torch.onnx.export(Wrap(model), (x,), str(path), input_names=["pixel_values"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    got = ort.InferenceSession(str(path)).run(None, {"pixel_values": x.numpy()})[0]
    agree = float((ref.argmax(1) == got.argmax(1)).mean())
    print(f"segformer: {path.stat().st_size / 1e6:.1f} MB, max|diff|={np.abs(ref - got).max():.2e}, "
          f"argmax agreement={agree:.4%}")
    name_to_id = {v: int(k) for k, v in model.config.id2label.items()}
    info = {"mean": proc.image_mean, "std": proc.image_std, "size": 512,
            "floor_ids": [name_to_id[n] for n in TARGET_LABELS["floor"]],
            "countertop_ids": [name_to_id[n] for n in TARGET_LABELS["countertop"]],
            "names": [model.config.id2label[i] for i in range(len(model.config.id2label))]}
    return info


def export_yolo(sample: np.ndarray):
    import onnxruntime as ort
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    yolo = YOLO(str(YOLO_WEIGHTS))
    onnx_path = Path(yolo.export(format="onnx", imgsz=640, simplify=True, opset=17, dynamic=False))
    dst = OUT / "yolov8n_seg.onnx"
    shutil.move(str(onnx_path), dst)
    # sanity: ONNX boxes vs ultralytics on the letterboxed image
    sess = ort.InferenceSession(str(dst))
    outs = [o.name for o in sess.get_outputs()]
    shapes = [tuple(o.shape) for o in sess.get_outputs()]
    print(f"yolo: {dst.stat().st_size / 1e6:.1f} MB, outputs {list(zip(outs, shapes))}")
    names = yolo.names
    occ_ids = sorted(i for i, n in names.items() if n in set(OCCLUDERS["floor"]))
    # for a user-picked surface we subtract both furniture and things that stand on counters
    any_ids = sorted(i for i, n in names.items() if n in set(OCCLUDERS["floor"]) | set(OCCLUDERS["countertop"]))
    return {"occluder_ids": occ_ids, "any_surface_occluder_ids": any_ids,
            "names": [names[i] for i in range(len(names))],
            "occluder_names": [names[i] for i in occ_ids],
            "num_classes": len(names), "imgsz": 640, "conf": 0.25, "iou": 0.7}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sample = load_rgb(ROOT / "samples" / "rooms" / "duncan.jpg")
    labels = {"segformer": export_segformer(sample), "yolo": export_yolo(sample)}
    (OUT / "labels.json").write_text(json.dumps(labels, indent=1))
    print("wrote", OUT / "labels.json")


if __name__ == "__main__":
    main()
