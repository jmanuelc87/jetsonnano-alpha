"""Train a simple CNN to predict 2D Gaussian heatmaps of the hand keypoints.

Each image is cropped to the first hand's bounding box (plus padding) and resized to
img_size x img_size. The network outputs one heatmap per keypoint (heat_size x heat_size).
The target for each joint is a 2D Gaussian centred on its labelled position. Joints with
visibility v == 0, or outside the crop, are excluded from the loss. Keypoints are read
back out as the argmax of each heatmap.

    python -m jetsonnano_alpha.train                       # train with the default hyperparameters
    python -m jetsonnano_alpha.train --tune                # search hyperparameters with Optuna
    python -m jetsonnano_alpha.train --params preprocess/best_params.json   # train with the tuned ones

Hyperparameters searched: img_size, heat_size, heat_sigma, lr, pad. The objective is
val_kp_err (lower is better): the mean distance between predicted and labelled joints,
in image pixels divided by the hand box size. Using the hand box (not the padded crop) as
the unit keeps the metric comparable across different pad and img_size values.
"""

import argparse
import json
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from huggingface_hub import snapshot_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

# Keypoint definition shared with infer_trt.py. Joint order matches the dataset
# (index 0 = wrist, which is the "palm" here). Skeleton indices are 1-based.
HAND_POSE = {
    "supercategory": "hand",
    "id": 1,
    "name": "hand",
    "keypoints": ["palm", "thumb_1", "thumb_2", "thumb_3", "thumb_4",
                  "index_finger_1", "index_finger_2", "index_finger_3", "index_finger_4",
                  "middle_finger_1", "middle_finger_2", "middle_finger_3", "middle_finger_4",
                  "ring_finger_1", "ring_finger_2", "ring_finger_3", "ring_finger_4",
                  "baby_finger_1", "baby_finger_2", "baby_finger_3", "baby_finger_4"],
    "skeleton": [[1, 5], [1, 9], [1, 13], [1, 17], [1, 21], [2, 3], [3, 4], [4, 5],
                 [6, 7], [7, 8], [8, 9], [10, 11], [11, 12], [12, 13],
                 [14, 15], [15, 16], [16, 17], [18, 19], [19, 20], [20, 21]],
}
HAND_POSE_PATH = os.path.join("preprocess", "hand_pose.json")  # read by infer_trt.py
BEST_PARAMS_PATH = os.path.join("preprocess", "best_params.json")  # written by --tune
STUDY_DB = "sqlite:///" + os.path.join("models", "optuna.db")  # lets --tune resume

NUM_JOINTS = len(HAND_POSE["keypoints"])
EPOCHS = 15
PATIENCE = 3  # stop after this many epochs without a val_kp_err improvement
BATCH_SIZE = 64
SAVE_PATH = os.path.join("models", "hand_keypoints_cnn.pt")
PARAMS_SAVE_PATH = os.path.join("models", "hand_keypoints_cnn.json")  # hyperparameters of that model
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Hyperparameters that --tune searches over. These are the defaults.
DEFAULT_PARAMS = {
    "img_size": 224,     # network input size (multiple of 16)
    "heat_size": 64,     # heatmap resolution (one map per keypoint)
    "heat_sigma": 2.0,   # Gaussian std-dev, in heatmap cells
    "lr": 1e-3,
    "pad": 0.1,          # fractional padding around the hand box
    "dilated": False,    # dilated convs instead of the last two poolings
}


def gaussian_heatmaps(xy, mask, size, sigma):
    """xy: (J, 2) normalised [0, 1] coords. mask: (J,). Returns (J, size, size).

    Cell i covers normalised range [i/size, (i+1)/size), so a point at u sits at
    cell coordinate u*size - 0.5. decode() reads the peak back with the same convention.
    """
    grid = torch.arange(size, dtype=torch.float32)
    cx = (xy[:, 0] * size - 0.5).view(-1, 1, 1)
    cy = (xy[:, 1] * size - 0.5).view(-1, 1, 1)
    gx = grid.view(1, 1, -1)
    gy = grid.view(1, -1, 1)
    g = torch.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * sigma ** 2))
    return g * mask.view(-1, 1, 1)


def decode(heat):
    """heat: (B, J, H, W). Returns (B, J, 2) normalised [0, 1] coords (argmax per map)."""
    B, J, H, W = heat.shape
    idx = heat.reshape(B, J, -1).argmax(dim=-1)
    y = (idx // W).float()
    x = (idx % W).float()
    return torch.stack([(x + 0.5) / W, (y + 0.5) / H], dim=-1)


class HandKeypointDataset(Dataset):
    """Reads an imagefolder split: <split>/metadata.jsonl plus the images beside it."""

    def __init__(self, split_dir, img_size, heat_size, heat_sigma, pad):
        self.split_dir = split_dir
        self.img_size, self.heat_size, self.heat_sigma, self.pad = img_size, heat_size, heat_sigma, pad
        with open(os.path.join(split_dir, "metadata.jsonl")) as f:
            # Skip records without a hand instance so every sample has a target.
            self.records = [r for r in map(json.loads, f) if r["keypoints"] and r["objects"]["bbox"]]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        ex = self.records[idx]
        img = Image.open(os.path.join(self.split_dir, ex["file_name"])).convert("RGB")
        W, H = img.size

        # First hand instance: its box and its 21 keypoints.
        x, y, w, h = ex["objects"]["bbox"][0]
        pad_w, pad_h = w * self.pad, h * self.pad
        left, top = max(0.0, x - pad_w), max(0.0, y - pad_h)
        right, bottom = min(W, x + w + pad_w), min(H, y + h + pad_h)
        crop_w, crop_h = right - left, bottom - top

        img = img.crop((left, top, right, bottom)).resize((self.img_size, self.img_size))
        x_t = TF.to_tensor(img)  # (3, H, W) in [0, 1]

        flat = ex["keypoints"][0]["keypoints"]  # [x, y, v, ...] x 21
        pts = torch.tensor(flat, dtype=torch.float32).view(NUM_JOINTS, 3)
        xy = pts[:, :2].clone()
        xy[:, 0] = (xy[:, 0] - left) / crop_w
        xy[:, 1] = (xy[:, 1] - top) / crop_h
        # Ignore unlabelled joints, and joints that fall outside the crop.
        inside = ((xy >= 0) & (xy <= 1)).all(dim=1).float()
        mask = (pts[:, 2] > 0).float() * inside
        heat = gaussian_heatmaps(xy, mask, self.heat_size, self.heat_sigma)

        # For val_kp_err: crop size in image pixels, and the hand box size as the error unit.
        crop_wh = torch.tensor([crop_w, crop_h], dtype=torch.float32)
        ref = torch.tensor(max(w, h, 1.0), dtype=torch.float32)
        return x_t, heat, xy, mask, crop_wh, ref


class KeypointCNN(nn.Module):
    """Encoder, decoder, then a resize to heat_size and one heatmap per joint.

    dilated=False: encoder downsamples 16x (four poolings), decoder upsamples 8x.
    dilated=True:  the last two encoder stages keep resolution (stride 8) and use dilated
                   3x3 convs with dilation 2 and 4 to grow the receptive field instead.
                   The decoder then only upsamples 4x.
    """

    def __init__(self, heat_size, dilated=False):
        super().__init__()
        self.heat_size = heat_size

        def down(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        def dilated_conv(c_in, c_out, d):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        def up(c_in, c_out):
            return nn.Sequential(
                nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        if dilated:
            self.encoder = nn.Sequential(
                down(3, 32), down(32, 64), down(64, 128),  # /8
                dilated_conv(128, 256, 2), dilated_conv(256, 256, 4),  # stays /8
            )
            self.decoder = nn.Sequential(up(256, 128), up(128, 64))  # /8 -> /2
            head_in = 64
        else:
            self.encoder = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 256))  # /16
            self.decoder = nn.Sequential(up(256, 128), up(128, 64), up(64, 32))  # /16 -> /2
            head_in = 32
        self.head = nn.Sequential(
            nn.Conv2d(head_in, NUM_JOINTS, 1),
            nn.Sigmoid(),  # heatmap values in [0, 1], matching the Gaussian targets
        )

    def forward(self, x):
        f = self.decoder(self.encoder(x))  # spatial size = input / 2
        if f.shape[-1] != self.heat_size:
            f = F.interpolate(f, size=(self.heat_size, self.heat_size),
                              mode="bilinear", align_corners=False)
        return self.head(f)  # (B, NUM_JOINTS, heat_size, heat_size)


PEAK_WEIGHT = 10.0  # extra weight on pixels near a joint, so zero-output maps are penalised


def masked_heatmap_mse(pred, target, mask):
    """MSE over labelled joints, with pixels near each peak weighted by (1 + PEAK_WEIGHT * target).

    Background pixels dominate heatmaps, so plain MSE can be lowered by predicting near-zero
    everywhere. Weighting by the target makes the peak region count much more.
    """
    weight = 1.0 + PEAK_WEIGHT * target
    sq = weight * (pred - target) ** 2 * mask[:, :, None, None]
    return sq.sum() / (mask.sum() * pred.shape[-2] * pred.shape[-1]).clamp(min=1.0)


def run_epoch(model, loader, optimizer=None):
    """Returns (heatmap MSE, val_kp_err = mean joint error in hand-box units)."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_err, n_visible, n = 0.0, 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for imgs, heats, xy, masks, crop_wh, ref in loader:
            imgs, heats, masks = imgs.to(DEVICE), heats.to(DEVICE), masks.to(DEVICE)
            preds = model(imgs)
            loss = masked_heatmap_mse(preds, heats, masks)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Distance between decoded and labelled joints, in image pixels,
            # divided by the hand box size (independent of pad and img_size).
            pred_xy = decode(preds.detach()).cpu()
            d_px = (pred_xy - xy) * crop_wh[:, None, :]
            dist = d_px.pow(2).sum(dim=-1).sqrt() / ref[:, None]
            m = masks.cpu()
            total_err += (dist * m).sum().item()
            n_visible += m.sum().item()
            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)
    return total_loss / n, total_err / max(n_visible, 1.0)


SEED = 42  # fixes the image subsets, batch order and initial weights


def make_loaders(root, params, train_n=None, val_n=None, seed=SEED):
    kw = {k: params[k] for k in ("img_size", "heat_size", "heat_sigma", "pad")}
    train_ds = HandKeypointDataset(os.path.join(root, "train"), **kw)
    val_ds = HandKeypointDataset(os.path.join(root, "valid"), **kw)

    def subset(ds, n):
        if not n or n >= len(ds):
            return ds
        return Subset(ds, random.Random(seed).sample(range(len(ds)), n))

    train_ds, val_ds = subset(train_ds, train_n), subset(val_ds, val_n)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}")
    g = torch.Generator().manual_seed(seed)  # batch order
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4,
                              generator=g)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=4)
    return train_loader, val_loader


def fit(params, root, epochs, train_n=None, val_n=None, trial=None, save_path=None, patience=None):
    """Train with `params`; returns the best val_kp_err.

    Prunes the Optuna `trial` if given. Stops early after `patience` epochs without improvement
    if `patience` is set (used for full training only, not for tuning trials).
    """
    print(f"params: {params}")
    random.seed(SEED)
    torch.manual_seed(SEED)  # initial weights
    train_loader, val_loader = make_loaders(root, params, train_n, val_n)

    model = KeypointCNN(params["heat_size"], params.get("dilated", False)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_err = float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        train_loss, _ = run_epoch(model, train_loader, optimizer)
        val_loss, val_err = run_epoch(model, val_loader)
        scheduler.step()
        print(f"epoch {epoch:02d}  train_mse {train_loss:.5f}  val_mse {val_loss:.5f}  "
              f"val_kp_err {val_err:.4f}", flush=True)
        if val_err < best_err:
            best_err = val_err
            epochs_without_improvement = 0
            if save_path:
                # Save CPU tensors so the checkpoint also loads on machines without GPU.
                cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
                torch.save(cpu_state, save_path)
        else:
            epochs_without_improvement += 1

        if trial is not None:
            import optuna
            trial.report(val_err, epoch - 1)  # pruners expect steps starting at 0
            if trial.should_prune():
                raise optuna.TrialPruned()

        if patience and epochs_without_improvement >= patience:
            print(f"early stop: no val_kp_err improvement for {patience} epochs")
            break
    return best_err


def tune(root, args):
    """Search img_size, heat_size, heat_sigma, lr and pad to minimise val_kp_err."""
    import optuna

    def objective(trial):
        params = {
            "img_size": trial.suggest_categorical("img_size", [128, 160, 192, 224, 300]),
            "heat_size": trial.suggest_categorical("heat_size", [32, 48, 64, 96]),
            "heat_sigma": trial.suggest_float("heat_sigma", 1.0, 4.0),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "pad": trial.suggest_float("pad", 0.0, 0.3),
            "dilated": trial.suggest_categorical("dilated", [False, True]),
        }
        return fit(params, root, args.tune_epochs, args.train_subset, args.val_subset, trial=trial)

    study = optuna.create_study(
        study_name="hand_keypoints", storage=STUDY_DB, load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=1, max_resource=args.tune_epochs, reduction_factor=3),
    )
    study.optimize(objective, n_trials=args.trials)

    print(f"best val_kp_err {study.best_value:.4f} with {study.best_params}")
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(study.best_params, f, indent=2)
    print(f"saved best hyperparameters to {BEST_PARAMS_PATH}; "
          f"train with: python -m jetsonnano_alpha.train --params {BEST_PARAMS_PATH}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tune", action="store_true", help="search hyperparameters with Optuna")
    p.add_argument("--trials", type=int, default=20, help="number of Optuna trials")
    p.add_argument("--tune-epochs", type=int, default=5, help="epochs per trial")
    p.add_argument("--train-subset", type=int, default=4000, help="training images per trial")
    p.add_argument("--val-subset", type=int, default=1000, help="validation images per trial")
    p.add_argument("--params", help="JSON file with hyperparameters, e.g. the --tune output")
    args = p.parse_args()

    print(f"Device: {DEVICE}")
    os.makedirs(os.path.dirname(HAND_POSE_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    with open(HAND_POSE_PATH, "w") as f:
        json.dump(HAND_POSE, f, indent=2)  # read by infer_trt.py
    root = snapshot_download(
        repo_id="pictograph/hand-keypoints",
        repo_type="dataset",
        allow_patterns=["train/*", "valid/*"],
    )

    if args.tune:
        tune(root, args)
        return

    params = dict(DEFAULT_PARAMS)
    if args.params:
        with open(args.params) as f:
            params.update(json.load(f))
    best = fit(params, root, EPOCHS, save_path=SAVE_PATH, patience=PATIENCE)
    with open(PARAMS_SAVE_PATH, "w") as f:
        json.dump(params, f, indent=2)  # img_size / heat_size / pad are needed at inference
    print(f"best val_kp_err {best:.4f}; saved to {SAVE_PATH} (hyperparameters in {PARAMS_SAVE_PATH})")


if __name__ == "__main__":
    main()
