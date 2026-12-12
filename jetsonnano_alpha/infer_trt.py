"""Streamlit app: run the hand-keypoint heatmap TensorRT engine on a webcam (run on the Jetson).

    streamlit run jetsonnano_alpha/infer_trt.py

Expects the engine built from the heatmap model in train.py (export_trt.py):
input `image` (1, 3, img_size, img_size) in [0, 1], output `keypoints` (1, 21, heat_size, heat_size),
one heatmap per joint. The hyperparameters (img_size, heat_size, pad) come from
models/hand_keypoints_cnn.json, which train.py writes next to the checkpoint. Joint names and
skeleton come from preprocess/hand_pose.json. The engine lives in models/.

The model has no hand detector. The first frame is cropped to the whole image; after that,
each frame is cropped to the box around the joints seen in the previous frame.

Needs `tensorrt` and `pycuda` (JetPack), plus streamlit, OpenCV and numpy. No PyTorch required.
"""

import json
import time

import cv2
import numpy as np
import streamlit as st


def load_config(path):
    """Read the training hyperparameters that the engine was built with."""
    with open(path) as f:
        cfg = json.load(f)
    missing = [k for k in ("img_size", "heat_size", "pad") if k not in cfg]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    return cfg


class TRTModel:
    """TensorRT engine wrapper. Use as a context manager.

    Streamlit runs each script rerun in its own thread, and a CUDA context is bound to
    the thread that made it. So the model is created and closed within one run (with
    its own context) rather than cached across reruns.
    """

    def __init__(self, engine_path):
        import pycuda.driver as cuda
        import tensorrt as trt

        self.cuda = cuda
        cuda.init()
        self.ctx = cuda.Device(0).make_context()
        try:
            logger = trt.Logger(trt.Logger.WARNING)
            with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
                self.engine = runtime.deserialize_cuda_engine(f.read())
            self.context = self.engine.create_execution_context()
            self.stream = cuda.Stream()

            # TensorRT 10 addresses tensors by name; 8.x (JetPack on the Nano) by binding index.
            self.by_name = hasattr(self.engine, "num_io_tensors")
            n = self.engine.num_io_tensors if self.by_name else self.engine.num_bindings
            self.host, self.dev, self.names = [], [], []
            self.in_idx = self.out_idx = None
            for i in range(n):
                if self.by_name:
                    name = self.engine.get_tensor_name(i)
                    shape = tuple(self.engine.get_tensor_shape(name))
                    dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                    is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                else:
                    name = self.engine.get_binding_name(i)
                    shape = tuple(self.engine.get_binding_shape(i))
                    dtype = trt.nptype(self.engine.get_binding_dtype(i))
                    is_input = self.engine.binding_is_input(i)
                host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
                self.host.append(host)
                self.dev.append(cuda.mem_alloc(host.nbytes))
                self.names.append(name)
                if is_input:
                    self.in_idx = i
                    self.in_shape = shape
                else:
                    self.out_idx = i
                    self.out_shape = shape
        except Exception:
            self.ctx.pop()
            raise

    def close(self):
        for d in self.dev:
            d.free()
        self.host, self.dev = [], []
        self.context = self.engine = self.stream = None
        self.ctx.pop()
        self.ctx.detach()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __call__(self, x):
        cuda = self.cuda
        np.copyto(self.host[self.in_idx], x.ravel())
        cuda.memcpy_htod_async(self.dev[self.in_idx], self.host[self.in_idx], self.stream)
        if self.by_name:
            for name, d in zip(self.names, self.dev):
                self.context.set_tensor_address(name, int(d))
            self.context.execute_async_v3(self.stream.handle)
        else:
            self.context.execute_async_v2([int(d) for d in self.dev], self.stream.handle)
        cuda.memcpy_dtoh_async(self.host[self.out_idx], self.dev[self.out_idx], self.stream)
        self.stream.synchronize()
        return self.host[self.out_idx].reshape(self.out_shape).astype(np.float32)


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


def run_camera(engine_path, hand_pose_path, config_path, camera, width, height, min_peak, view):
    """Read the webcam, run the engine and render frames into `view` until the app reruns."""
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

        with TRTModel(engine_path) as model:
            if tuple(model.in_shape) != (1, 3, img_size, img_size):
                st.error(f"Engine input {model.in_shape} does not match {config_path} "
                         f"(img_size {img_size})")
                return
            if tuple(model.out_shape) != (1, num_joints, heat_size, heat_size):
                st.error(f"Engine output {model.out_shape} does not match {config_path} "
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
        engine_path = st.text_input("Engine file", "models/hand_keypoints_cnn.engine")
        hand_pose_path = st.text_input("hand_pose.json", "preprocess/hand_pose.json")
        config_path = st.text_input("Training config", "models/hand_keypoints_cnn.json")
        camera = st.number_input("Camera index", min_value=0, value=0, step=1)
        width = st.number_input("Width", min_value=160, value=640, step=160)
        height = st.number_input("Height", min_value=120, value=480, step=120)
        min_peak = st.slider("Min joint confidence", 0.0, 1.0, 0.3, 0.05)

    run = st.checkbox("Run camera")
    view = st.empty()
    if run:
        run_camera(engine_path, hand_pose_path, config_path, int(camera), int(width), int(height),
                   float(min_peak), view)
    else:
        st.caption("Camera is off.")


main()
