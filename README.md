# 🛡️ DeepShield — Deepfake Face Detector

Streamlit app that estimates whether a face **photo or video** is AI-generated. A MobileNetV3-Small
(ImageNet-pretrained) is fine-tuned on the *140k Real and Fake Faces* dataset (real photos vs. StyleGAN faces).
Faces are found with **OpenCV's YuNet DNN detector** (Haar cascade as a visible fallback), cropped, and scored.
For videos, frames are sampled evenly, each face is scored, and the per-frame scores are averaged.
A Grad-CAM heatmap shows what pushed the score toward "fake".

## Results
Run the evaluation (below) and paste the numbers from `reports/metrics_test.json` here.
Numbers shown in the app come from those files — nothing is hard-coded.

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Test (held out) | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

## Face detection (OpenCV)
`utils/preprocess.py` uses `cv2.FaceDetectorYN` with OpenCV's YuNet model (`face_detection_yunet_2023mar.onnx`,
~233 kB). On first run the file is downloaded to `model/weights/` and verified against the official SHA-256;
commit it to the repo so deployments don't need to download it. If YuNet can't be used, the app falls back to
OpenCV's Haar cascade and the sidebar says so. Use OpenCV 4.x (`opencv-python-headless>=4.9,<5`).

## Label convention
`ImageFolder` sorts folders alphabetically → `fake = 0`, `real = 1`. The network outputs **P(real)**, so
`P(fake) = 1 − output`. This is handled in `model/predict.py`; do not flip it anywhere else.

## Setup
```bash
pip install -r requirements-dev.txt
python download_dataset.py        # needs KAGGLE_USERNAME / KAGGLE_KEY, or attach the dataset in a Kaggle notebook
```
Expected layout: `data/real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/`

## Train
```bash
# Laptop / CPU - quick, lower accuracy (128 px)
python model/train.py

# GPU (Kaggle / Colab) - recommended: 224 px, many more images
python model/train.py --data_dir /kaggle/input/140k-real-and-fake-faces --subset 20000 --val_subset 0 --epochs 8
```
Weights are saved to `model/weights/deepfake_detector.pth` (with the input size stored inside).

## Evaluate
```bash
python model/evaluate.py --split valid      # picks the decision threshold (validation data only)
python model/evaluate.py --split test       # final numbers on the held-out test split
python model/evaluate.py --ood_dir my_photos   # your own photos: my_photos/real and my_photos/fake
python model/evaluate.py --video_dir my_videos --frames 24   # videos: my_videos/real and my_videos/fake
```
Add `--limit 500` for a quick check. Outputs go to `reports/` (JSON + PNG charts).

## Run the app
```bash
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
Push the repo (including `model/weights/deepfake_detector.pth` and `reports/`), then create an app at
share.streamlit.io pointing at `app.py`.

## Limitations
- Trained on one kind of fake (StyleGAN). Face-swaps and diffusion images may not be detected.
- Works on faces only. No face found → no verdict.
- Video verdicts average single-frame predictions: no motion, lip-sync or audio analysis. The decision threshold was tuned on still images.
- Streamlit's default upload limit is 200 MB (`server.maxUploadSize` in `.streamlit/config.toml` changes it).
- Output is a probability, not proof. Heatmaps show what the model reacted to, not why an image is fake.

## Project layout
```
app.py                  Streamlit UI
model/model.py          network
model/data.py           dataset helpers + augmentation
model/train.py          training
model/evaluate.py       honest evaluation + threshold selection
model/predict.py        loading + inference
model/metrics.py        accuracy / F1 / ROC-AUC (NumPy only)
utils/preprocess.py     OpenCV face detection (YuNet) + square crop
utils/video.py          frame sampling, per-frame scoring, aggregation
utils/visualize.py      Grad-CAM
```
