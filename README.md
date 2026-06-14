# DeepShield – Deepfake Image Detection Platform

DeepShield is an end-to-end deepfake image detection platform built using PyTorch and Streamlit. The system analyzes facial images and classifies them as **Real** or **Fake** using a fine-tuned MobileNetV3-Small model. It also provides Grad-CAM visualizations to highlight the image regions that influenced the model's prediction.

## Features

* Deepfake face image detection
* MobileNetV3-Small based classifier
* Automated face extraction using MTCNN
* Haar Cascade fallback for robust face detection
* Grad-CAM explainability visualizations
* Interactive Streamlit web interface
* Real-time image analysis and confidence scoring

## Tech Stack

* Python
* PyTorch
* Streamlit
* OpenCV
* NumPy
* Pandas
* Matplotlib
* MTCNN

## Model Architecture

* Backbone: MobileNetV3-Small (ImageNet Pretrained)
* Input Size: 128 × 128 RGB Images
* Output: Probability of image being fake
* Face Detection: MTCNN + Haar Cascade Fallback

## Dataset

The model was trained on the **140k Real and Fake Faces Dataset** from Kaggle.

For faster experimentation and CPU-based training, a curated subset of approximately 5,000 images was used.

## Training Configuration

* Loss Function: Focal Loss
* Optimizer: AdamW
* Learning Rate Scheduler: OneCycleLR
* Data Augmentation:

  * Random Horizontal Flip
  * Color Jitter
  * Random Crop

## Performance

| Metric              | Score                |
| ------------------- | -------------------- |
| Validation Accuracy | 81.0%                |
| F1 Score            | 0.818                |
| Inference Time      | < 1 second per image |

## Project Structure

```text
DeepfakeDetection/
│
├── app.py
├── diagnose.py
├── download_dataset.py
│
├── model/
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── weights/
│       └── deepfake_detector.pth
│
├── utils/
│   ├── preprocess.py
│   └── visualize.py
│
├── data/
│   ├── train.csv
│   ├── valid.csv
│   └── test.csv
│
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/neph-thys/DeepfakeDetection.git
cd DeepfakeDetection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Explainability with Grad-CAM

DeepShield integrates Grad-CAM visualizations to improve model interpretability by highlighting facial regions that contribute most to the classification decision.

## Future Improvements

* Video deepfake detection
* Transformer-based architectures
* Multi-face analysis
* Cloud deployment
* Model benchmarking on larger datasets


**Built as a computer vision and deep learning project focused on media authenticity and AI-generated content detection.**
