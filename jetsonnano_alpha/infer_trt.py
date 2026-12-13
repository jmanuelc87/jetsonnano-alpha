"""Streamlit app: run the hand-keypoint heatmap model (models/hand_keypoints_cnn.pt) on a webcam.

    streamlit run jetsonnano_alpha/infer_trt.py

Expects the checkpoint written by train.py: input (1, 3, img_size, img_size) in [0, 1],
output (1, 21, heat_size, heat_size), one heatmap per joint. The hyperparameters (img_size, heat_size, pad) come from
models/hand_keypoints_cnn.json, which train.py writes next to the checkpoint. Joint names and
skeleton come from preprocess/hand_pose.json. The checkpoint lives in models/.

The model has no hand detector. The first frame is cropped to the whole image; after that,
each frame is cropped to the box around the joints seen in the previous frame.

Needs PyTorch, streamlit, OpenCV and numpy. Run with `python3 -m streamlit run ...` from the
project root so that `jetsonnano_alpha` can be imported.
"""

import json
import os
import sys
import time

import cv2
import numpy as np
import streamlit as st

# Streamlit runs this file as a script, so the project root is not on sys.path by default.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NUM_HEAT_JOINTS = 21  # one heatmap per joint in hand_pose.json


def load_config(path):
    """Read the training hyperparameters that the checkpoint was trained with."""
    with open(path) as f:
        cfg = json.load(f)
    missing = [k for k in ("img_size", "heat_size", "pad") if k not in cfg]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    return cfg


def fix_conv_transpose_converter():
    """Replace torch2trt's conv_transpose2d converter, which uses the wrong channel count.

    The built-in converter sets out_channels = weight.shape[0]. For a transposed convolution
    the weight is (in_channels, out_channels / groups, kH, kW), so that is the *input* channel
    count. TensorRT then rejects the layer ("kernel weights has count ... but ... was
    expected") and the conversion fails further down. This version uses weight.shape[1].
    """
    import tensorrt as trt
    from torch2trt.torch2trt import add_missing_trt_tensors, get_arg, tensorrt_converter

    def pair(v):
        return tuple(v) if isinstance(v, (tuple, list)) else (v, v)

    @tensorrt_converter("torch.nn.functional.conv_transpose2d")
    def convert_conv_transpose2d(ctx):
        # F.conv_transpose2d(input, weight, bias, stride, padding, output_padding, groups, dilation)
        inp = get_arg(ctx, "input", 0, None)
        weight = get_arg(ctx, "weight", 1, None)
        bias = get_arg(ctx, "bias", 2, None)
        stride = pair(get_arg(ctx, "stride", 3, 1))
        padding = pair(get_arg(ctx, "padding", 4, 0))
        groups = get_arg(ctx, "groups", 6, 1)
        input_trt = add_missing_trt_tensors(ctx.network, [inp])[0]

        layer = ctx.network.add_deconvolution_nd(
            input=input_trt,
            num_output_maps=int(weight.shape[1]) * groups,
            kernel_shape=tuple(weight.shape[2:]),
            kernel=weight.detach().cpu().numpy(),
            bias=bias.detach().cpu().numpy() if bias is not None else trt.Weights(),
        )
        layer.stride_nd = stride
        layer.padding_nd = padding
        layer.num_groups = groups
        ctx.method_return._trt = layer.get_output(0)


class TorchModel:
    """Hand-keypoint model run through torch2trt on the Jetson. Use as a context manager.

    The first run converts the PyTorch checkpoint to TensorRT and saves the converted
    weights next to it (`<name>_trt.pth`). Later runs load that file, so the conversion
    happens once. Input is (1, 3, img_size, img_size) float32 in [0, 1]; output is
    (1, J, heat_size, heat_size).
    """

    def __init__(self, weights_path, config_path):
        import os

        import torch
        from torch2trt import TRTModule, torch2trt

        from jetsonnano_alpha.train import DEVICE, KeypointCNN

        cfg = load_config(config_path)
        self.torch, self.device = torch, DEVICE
        heat_size = int(cfg["heat_size"])
        size = int(cfg["img_size"])
        self.in_shape = (1, 3, size, size)

        trt_path = os.path.splitext(weights_path)[0] + "_trt.pth"
        if os.path.exists(trt_path):
            self.model = TRTModule()
            self.model.load_state_dict(torch.load(trt_path, map_location="cpu"))
        else:
            net = KeypointCNN(heat_size, bool(cfg.get("dilated", False)))
            net.load_state_dict(torch.load(weights_path, map_location="cpu"))
            net = net.to(DEVICE).eval()
            fix_conv_transpose_converter()
            example = torch.ones(self.in_shape, device=DEVICE)
            self.model = torch2trt(net, [example], fp16_mode=True)
            torch.save(self.model.state_dict(), trt_path)
            del net

        self.out_shape = (1, NUM_HEAT_JOINTS, heat_size, heat_size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.model = None

    def __call__(self, x):
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).to(self.device))
        return out.cpu().numpy().astype(np.float32)


def crop_box(bbox, W, H, pad):
    """Padded, frame-clamped crop box (left, top, right, bottom). bbox is (x, y, w, h)."""
    x, y, w, h = bbox
    return (max(0.0, x - w * pad), max(0.0, y - h * pad),
            min(float(W), x + w + w * pad), min(float(H), y + h + h * pad))


def preprocess(rgb, box, img_size):
    """rgb: HxWx3 uint8 RGB frame -> (1, 3, img_size, img_size) float32 in [0, 1]."""
    l, t, r, b = (int(round(v)) for v in box)
    crop = cv2.resize(rgb[t:b, l:r], (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    arr = crop.astype(np.float32) / 255.0  # no mean/std, as in training
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def decode(heat):
    """heat: (J, H, W) heatmaps. Returns (J, 2) normalised [0, 1] coords and (J,) peak values.

    Matches train.py decode(): cell i is centred at (i + 0.5) / size.
    """
    J, H, W = heat.shape
    flat = heat.reshape(J, -1)
    idx = flat.argmax(axis=1)
    norm = np.stack([((idx % W) + 0.5) / W, ((idx // W) + 0.5) / H], axis=1)
    return norm, flat.max(axis=1)


def to_frame_coords(norm, box):
    """Map (J, 2) crop-normalised coords back to pixel coords in the full frame."""
    left, top, right, bottom = box
    return norm * np.array([right - left, bottom - top]) + np.array([left, top])


def draw_pose(frame_bgr, pts, visible, skeleton):
    """Draw visible joints and the bones between them onto a BGR frame, in place.

    skeleton: list of [a, b] pairs, 1-based, as in hand_pose.json.
    """
    r = max(2, min(frame_bgr.shape[:2]) // 100)
    for a, b in skeleton:
        ia, ib = a - 1, b - 1
        if visible[ia] and visible[ib]:
            cv2.line(frame_bgr, tuple(int(v) for v in pts[ia]), tuple(int(v) for v in pts[ib]),
                     (0, 255, 0), max(1, r // 2))
    for (x, y), ok in zip(pts, visible):
        if ok:
            cv2.circle(frame_bgr, (int(x), int(y)), r, (0, 0, 255), -1)


def run_camera(weights_path, hand_pose_path, config_path, camera, width, height, min_peak, view):
    """Read the webcam, run the model and render frames into `view` until the app reruns."""
    with open(hand_pose_path) as f:
        hand_pose = json.load(f)
    skeleton = hand_pose["skeleton"]
    num_joints = len(hand_pose["keypoints"])
    cfg = load_config(config_path)
    img_size, heat_size, pad = int(cfg["img_size"]), int(cfg["heat_size"]), float(cfg["pad"])

    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            st.error(f"Cannot open camera {camera}")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        with TorchModel(weights_path, config_path) as model:
            if tuple(model.in_shape) != (1, 3, img_size, img_size):
                st.error(f"Model input {model.in_shape} does not match {config_path} "
                         f"(img_size {img_size})")
                return
            if tuple(model.out_shape) != (1, num_joints, heat_size, heat_size):
                st.error(f"Model output {model.out_shape} does not match {config_path} "
                         f"(heat_size {heat_size}) and hand_pose.json ({num_joints} joints)")
                return

            box = None  # (x, y, w, h) of the hand in the last frame; None = whole frame
            fps, frames, t_fps = 0.0, 0, time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    st.error("Camera read failed")
                    return

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                H, W = rgb.shape[:2]
                crop = crop_box(box, W, H, pad) if box else (0.0, 0.0, float(W), float(H))
                heat = model(preprocess(rgb, crop, img_size)).reshape(num_joints, heat_size, heat_size)

                norm, peaks = decode(heat)
                pts = to_frame_coords(norm, crop)
                visible = peaks >= min_peak

                # Track: the next frame is cropped around the joints seen in this one.
                if visible.sum() >= 3:
                    vx, vy = pts[visible, 0], pts[visible, 1]
                    x0, y0 = vx.min(), vy.min()
                    bw, bh = vx.max() - x0, vy.max() - y0
                    box = (x0, y0, bw, bh) if bw > 8 and bh > 8 else None
                else:
                    box = None

                draw_pose(frame, pts, visible, skeleton)
                frames += 1
                now = time.perf_counter()
                if now - t_fps >= 1.0:
                    fps, frames, t_fps = frames / (now - t_fps), 0, now
                cv2.putText(frame, f"{fps:.1f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2)
                view.image(frame, channels="BGR", use_column_width=True)
    finally:
        # Reached on error, and when Streamlit interrupts the loop because a widget changed.
        cap.release()


def main():
    st.set_page_config(page_title="Hand keypoints (TensorRT)")
    st.title("Hand keypoints (TensorRT)")

    with st.sidebar:
        weights_path = st.text_input("Model weights", "models/hand_keypoints_cnn.pt")
        hand_pose_path = st.text_input("hand_pose.json", "preprocess/hand_pose.json")
        config_path = st.text_input("Training config", "models/hand_keypoints_cnn.json")
        camera = st.number_input("Camera index", min_value=0, value=0, step=1)
        width = st.number_input("Width", min_value=160, value=640, step=160)
        height = st.number_input("Height", min_value=120, value=480, step=120)
        min_peak = st.slider("Min joint confidence", 0.0, 1.0, 0.3, 0.05)

    run = st.checkbox("Run camera")
    view = st.empty()
    if run:
        run_camera(weights_path, hand_pose_path, config_path, int(camera), int(width), int(height),
                   float(min_peak), view)
    else:
        st.caption("Camera is off.")


main()
