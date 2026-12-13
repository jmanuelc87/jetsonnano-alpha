# Jetson Nano Alpha

Real-time hand keypoint detection built for the NVIDIA Jetson Nano. A lightweight CNN predicts hand joint heatmaps from camera images. It is trained on the FreiHAND dataset, tuned with Optuna, exported to ONNX and run with TensorRT behind a Streamlit app.

<p align="center">
  <img src="media/cap01.png" width="45%" alt="Capture 1">
  &nbsp;
  <img src="media/cap02.png" width="45%" alt="Capture 2">
</p>

## Features

- Hand keypoint CNN trained with a heatmap loss weighted toward joint peaks
- FreiHAND dataset support, with joinable datasets and bfloat16 training
- Hyperparameter search with Optuna
- TensorRT inference and a Streamlit demo app
- Script to predict on a random validation image

## Project layout

| Path | Description |
| --- | --- |
| `jetsonnano_alpha/train.py` | Training and tuning |
| `jetsonnano_alpha/datasets.py` | Dataset loading |
| `jetsonnano_alpha/infer_trt.py` | TensorRT inference |
| `jetsonnano_alpha/predict_val.py` | Predict on a random validation image |
| `models/` | Trained weights and Optuna study |
| `preprocess/` | Best hyperparameters and hand pose definition |

## Installation

```bash
pip install -r requirements.txt
```
