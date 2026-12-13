"""Run the trained model on a random validation image and save the result as a PNG.

    python -m jetsonnano_alpha.predict_val                  # random image
    python -m jetsonnano_alpha.predict_val --seed 7         # reproducible pick
    python -m jetsonnano_alpha.predict_val --out out.png

The image is cropped to the hand box exactly as in training. Predicted joints are drawn in
red and labelled joints in green, with the skeleton from preprocess/hand_pose.json.
"""

import argparse
import json
import os
import random

import torch
import torchvision.transforms.functional as TF
from huggingface_hub import snapshot_download
from PIL import ImageDraw

from jetsonnano_alpha.datasets import HFHandDataset
from jetsonnano_alpha.train import (DEVICE, HAND_POSE_PATH, PARAMS_SAVE_PATH, SAVE_PATH,
                                    KeypointCNN, decode)

SCALE = 3  # upscale factor for the saved image


def draw(img, pts, skeleton, color):
    """pts: (J, 2) pixel coords in img. skeleton: 1-based joint index pairs."""
    d = ImageDraw.Draw(img)
    for a, b in skeleton:
        d.line([tuple(pts[a - 1]), tuple(pts[b - 1])], fill=color, width=2)
    for x, y in pts:
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=color)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=SAVE_PATH)
    p.add_argument("--config", default=PARAMS_SAVE_PATH, help="hyperparameters of the weights")
    p.add_argument("--hand-pose", default=HAND_POSE_PATH)
    p.add_argument("--seed", type=int, help="seed for picking the image (default: random)")
    p.add_argument("--out", default=os.path.join("outputs", "val_prediction.png"))
    args = p.parse_args()

    with open(args.config) as f:
        params = json.load(f)
    with open(args.hand_pose) as f:
        skeleton = json.load(f)["skeleton"]

    root = snapshot_download(repo_id="pictograph/hand-keypoints", repo_type="dataset",
                             allow_patterns=["valid/*"])
    ds = HFHandDataset(os.path.join(root, "valid"),
                       **{k: params[k] for k in ("img_size", "heat_size", "heat_sigma", "pad")})
    idx = random.Random(args.seed).randrange(len(ds))
    x_t, _, xy, mask, _, _ = ds[idx]

    model = KeypointCNN(params["heat_size"], params.get("dilated", False))
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(DEVICE).eval()
    with torch.no_grad():
        pred = decode(model(x_t[None].to(DEVICE)).cpu())[0]  # (J, 2) normalised

    img = TF.to_pil_image(x_t).resize((params["img_size"] * SCALE,) * 2)
    size = img.width
    draw(img, (xy * size).tolist(), skeleton, (0, 200, 0))    # labelled: green
    draw(img, (pred * size).tolist(), skeleton, (230, 0, 0))  # predicted: red

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    img.save(args.out)

    err = ((pred - xy).norm(dim=-1) * mask).sum() / mask.sum().clamp(min=1)
    print(f"val image #{idx}: mean joint error {err:.4f} (fraction of crop); saved to {args.out}")


if __name__ == "__main__":
    main()
