"""Hand keypoint datasets. Each sample is the hand cropped to its box (plus padding), resized
to img_size x img_size, with one 2D Gaussian heatmap per joint as the target.

    HFHandDataset      the Hugging Face `pictograph/hand-keypoints` imagefolder splits
    FreiHandDataset    FreiHAND v2 (https://github.com/lmb-freiburg/freihand)

Both return (image, heatmaps, xy, mask, crop_wh, ref) and use the same 21-joint order
(0 = wrist, then thumb, index, middle, ring, little finger, each from base to tip).
Adding another dataset only needs a `load(idx)` that returns the image, the hand box
and the joints. concatenate_datasets() joins several of them into one, like the
Hugging Face `datasets.concatenate_datasets`.
"""

import http.client
import json
import os
import time
import urllib.error
import urllib.request
import zipfile

import albumentations as A
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

FREIHAND_URL = "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip"
FREIHAND_EVAL_URL = "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2_eval.zip"


def gaussian_heatmaps(xy, mask, size, sigma):
    """xy: (J, 2) normalised [0, 1] coords. mask: (J,). Returns (J, size, size).

    Cell i covers normalised range [i/size, (i+1)/size), so a point at u sits at
    cell coordinate u*size - 0.5. decode() in train.py reads the peak back with the same convention.
    """
    grid = torch.arange(size, dtype=torch.float32)
    cx = (xy[:, 0] * size - 0.5).view(-1, 1, 1)
    cy = (xy[:, 1] * size - 0.5).view(-1, 1, 1)
    gx = grid.view(1, 1, -1)
    gy = grid.view(1, -1, 1)
    g = torch.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * sigma ** 2))
    return g * mask.view(-1, 1, 1)


def hand_augmentation():
    """Random geometric augmentation for training, using the `xy` keypoint format.

    Keypoints keep their visibility column as an extra trailing column; `remove_invisible=False`
    keeps joints pushed out of the crop in the array so they can be masked out afterwards.
    """
    # Newer Albumentations releases renamed KeypointParams' `format` to `coord_format`.
    try:
        keypoint_params = A.KeypointParams(coord_format="xy", remove_invisible=False)  # type: ignore
    except TypeError:
        keypoint_params = A.KeypointParams(format="xy", remove_invisible=False)

    return A.Compose(
        [
            A.Perspective(scale=(0.02, 0.08), p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                     rotate=(-30, 30), shear=(-10, 10), p=0.5),
        ],
        keypoint_params=keypoint_params,
    )


class HandKeypointDataset(Dataset):
    """Base class: crop to the hand box, resize, and build the heatmap targets.

    Subclasses set up their records and implement load(idx), returning
    (PIL RGB image, (x, y, w, h) hand box in pixels, (J, 3) float tensor of [x, y, v] in pixels).

    augment: apply random Perspective and Affine transforms to the resized crop (training only).
    """

    def __init__(self, img_size, heat_size, heat_sigma, pad, augment=False):
        self.img_size, self.heat_size, self.heat_sigma, self.pad = img_size, heat_size, heat_sigma, pad
        self.transform = hand_augmentation() if augment else None

    def load(self, idx):
        raise NotImplementedError

    def __getitem__(self, idx):
        img, (x, y, w, h), pts = self.load(idx)
        W, H = img.size

        pad_w, pad_h = w * self.pad, h * self.pad
        left, top = max(0.0, x - pad_w), max(0.0, y - pad_h)
        right, bottom = min(W, x + w + pad_w), min(H, y + h + pad_h)
        crop_w, crop_h = right - left, bottom - top

        img = img.crop((left, top, right, bottom)).resize((self.img_size, self.img_size))

        xy = pts[:, :2].clone()
        xy[:, 0] = (xy[:, 0] - left) / crop_w
        xy[:, 1] = (xy[:, 1] - top) / crop_h

        if self.transform is not None:
            # Albumentations works on HWC numpy images with keypoints in crop pixels.
            keypoints = np.column_stack([
                xy.numpy() * self.img_size,
                pts[:, 2].numpy(),
            ]).astype(np.float32)
            out = self.transform(image=np.asarray(img), keypoints=keypoints)
            img = Image.fromarray(out["image"])
            keypoints = np.asarray(out["keypoints"], dtype=np.float32)
            xy = torch.from_numpy(keypoints[:, :2] / self.img_size)
            visible = torch.from_numpy(keypoints[:, 2])
        else:
            visible = pts[:, 2]

        x_t = TF.to_tensor(img)  # (3, H, W) in [0, 1]

        # Ignore unlabelled joints, and joints that fall outside the crop.
        inside = ((xy >= 0) & (xy <= 1)).all(dim=1).float()
        mask = (visible > 0).float() * inside
        heat = gaussian_heatmaps(xy, mask, self.heat_size, self.heat_sigma)

        # For val_kp_err: crop size in image pixels, and the hand box size as the error unit.
        crop_wh = torch.tensor([crop_w, crop_h], dtype=torch.float32)
        ref = torch.tensor(max(w, h, 1.0), dtype=torch.float32)
        return x_t, heat, xy, mask, crop_wh, ref


class HFHandDataset(HandKeypointDataset):
    """Reads an imagefolder split: <split>/metadata.jsonl plus the images beside it."""

    def __init__(self, split_dir, img_size, heat_size, heat_sigma, pad, augment=False):
        super().__init__(img_size, heat_size, heat_sigma, pad, augment=augment)
        self.split_dir = split_dir
        with open(os.path.join(split_dir, "metadata.jsonl")) as f:
            # Skip records without a hand instance so every sample has a target.
            self.records = [r for r in map(json.loads, f) if r["keypoints"] and r["objects"]["bbox"]]

    def __len__(self):
        return len(self.records)

    def load(self, idx):
        ex = self.records[idx]
        img = Image.open(os.path.join(self.split_dir, ex["file_name"])).convert("RGB")
        bbox = ex["objects"]["bbox"][0]  # first hand instance
        flat = ex["keypoints"][0]["keypoints"]  # [x, y, v, ...] x 21
        return img, bbox, torch.tensor(flat, dtype=torch.float32).view(-1, 3)


class FreiHandDataset(HandKeypointDataset):
    """FreiHAND v2: <root>/<split>/rgb/%08d.jpg with <root>/<split>_K.json and <split>_xyz.json.

    The labels are 3D joints in camera space (metres) and the camera matrix K. The 2D joints
    are the projection K @ xyz, and the hand box is the box around them. All joints are
    labelled (including occluded ones), so only the crop decides which count.

    split: "training" (32560 samples) or "evaluation" (3960 samples).
    versions: for "training", which renderings of each sample to include, from
        gs (green screen), hom (homogenised), sample and auto. "evaluation" only has gs.
    """

    VERSIONS = ("gs", "hom", "sample", "auto")

    def __init__(self, root, img_size, heat_size, heat_sigma, pad, split="training", versions=("gs",),
                 augment=False):
        super().__init__(img_size, heat_size, heat_sigma, pad, augment=augment)
        if split == "evaluation":
            versions = ("gs",)
        bad = [v for v in versions if v not in self.VERSIONS]
        if bad:
            raise ValueError(f"unknown FreiHAND versions {bad}; choose from {self.VERSIONS}")
        self.rgb_dir = os.path.join(root, split, "rgb")

        with open(os.path.join(root, f"{split}_K.json")) as f:
            K = np.array(json.load(f), dtype=np.float64)  # (N, 3, 3)
        with open(os.path.join(root, f"{split}_xyz.json")) as f:
            xyz = np.array(json.load(f), dtype=np.float64)  # (N, 21, 3)
        if len(K) != len(xyz):
            raise ValueError(f"{split}: {len(K)} camera matrices but {len(xyz)} joint sets")
        proj = np.einsum("nij,nkj->nki", K, xyz)  # K @ xyz for every joint
        self.uv = (proj[..., :2] / proj[..., 2:]).astype(np.float32)  # (N, 21, 2) pixels

        self.n = len(xyz)  # unique samples; version v of sample i is image i + v * n
        self.version_offsets = [self.VERSIONS.index(v) for v in versions]

    def __len__(self):
        return self.n * len(self.version_offsets)

    def load(self, idx):
        version, i = divmod(idx, self.n)
        file_idx = i + self.n * self.version_offsets[version]
        img = Image.open(os.path.join(self.rgb_dir, f"{file_idx:08d}.jpg")).convert("RGB")

        uv = self.uv[i]
        x0, y0 = uv.min(axis=0)
        x1, y1 = uv.max(axis=0)
        pts = torch.cat([torch.from_numpy(uv), torch.ones(len(uv), 1)], dim=1)  # v = 1: labelled
        return img, (float(x0), float(y0), float(x1 - x0), float(y1 - y0)), pts


def concatenate_datasets(datasets):
    """Join datasets end to end into one (a single dataset is returned as is)."""
    return datasets[0] if len(datasets) == 1 else ConcatDataset(list(datasets))


def download_resumable(url, dest, retries=10, chunk=1 << 20):
    """Download `url` to `dest`, resuming from a partial file after dropped connections.

    urlretrieve restarts from zero on every failure; for a multi-GB file that often never
    finishes. Here each attempt asks the server for the bytes it is missing (HTTP Range),
    and the file is only accepted once its size matches the server's Content-Length.
    """
    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status == 206:
                    total = have + int(r.headers["Content-Length"])
                    mode = "ab"
                else:
                    # Fresh download, or the server ignored Range and sent the whole file.
                    total = int(r.headers["Content-Length"])
                    have, mode = 0, "wb"
                print(f"  {have / 1e6:.0f} of {total / 1e6:.0f} MB", flush=True)
                with open(dest, mode) as f:
                    while True:
                        data = r.read(chunk)
                        if not data:
                            break
                        f.write(data)
            if os.path.getsize(dest) == total:
                return
            print(f"  connection ended early (attempt {attempt}/{retries}); resuming")
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            print(f"  download interrupted (attempt {attempt}/{retries}): {e}; resuming")
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"could not download {url} after {retries} attempts")


def download_freihand(root, url=FREIHAND_URL, sentinel=None):
    """Download the FreiHAND zip into `root`, unpack it there, and return the dataset folder
    (the one that holds training/ or evaluation/).

    Nothing is downloaded again when the zip was already unpacked: a `.<zip>.done` marker is
    left after a successful unpack, and `sentinel` (a file the zip always contains, such as
    training_xyz.json) also counts, so folders unpacked by hand are reused.
    """
    os.makedirs(root, exist_ok=True)
    marker = os.path.join(root, "." + os.path.basename(url) + ".done")
    already = os.path.exists(marker) or (sentinel is not None and os.path.exists(os.path.join(root, sentinel)))
    if already:
        print(f"{os.path.basename(url)} already unpacked in {root}; skipping download")
    else:
        zip_path = os.path.join(root, os.path.basename(url))
        if not os.path.exists(zip_path):
            print(f"downloading {url}")
            download_resumable(url, zip_path + ".part")
            os.replace(zip_path + ".part", zip_path)
        print(f"unpacking {zip_path}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
        os.remove(zip_path)  # the unpacked files are what we use; the zip is several GB
        open(marker, "w").close()
    return find_freihand_root(root)


def find_freihand_root(root):
    """The folder under `root` (or `root` itself) that contains training/ or evaluation/."""
    for dirpath, dirnames, _ in os.walk(root):
        if "training" in dirnames or "evaluation" in dirnames:
            return dirpath
    raise FileNotFoundError(f"no training/ or evaluation/ folder found under {root}")
