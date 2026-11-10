# AI-Based Traffic Violation Detection System

A computer vision system that detects motorcycle riders without helmets in traffic videos, tracks each rider across frames, and logs violations with time stamps. Results are shown in a Streamlit dashboard and can be exported as CSV and an annotated video.

## Features
- Helmet / No-Helmet detection using a YOLOv8 model
- Multi-object tracking with ByteTrack
- Violation log with track ID, frame number, time, and confidence
- Streamlit dashboard for video upload, live preview, and downloads
- Export: annotated video (output.mp4) and violation log (violations.csv)

## Tech Stack
- Python, OpenCV, Ultralytics YOLOv8, ByteTrack
- Pandas for the violation log
- Streamlit for the web dashboard

## Project Structure

    traffic_violation/
    ├── train.py          # Train YOLOv8 on the helmet dataset
    ├── detect.py         # Video inference, tracking, and violation logging
    ├── app.py            # Streamlit dashboard
    ├── data.yaml         # Dataset config (3 classes)
    ├── requirements.txt  # Dependencies
    └── runs/helmet/weights/best.pt   # Trained model weights

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Dataset
Helmet detection dataset from Roboflow Universe (YOLOv8 format), by naratipws, licensed under MIT. Project: motorcycle-helmet-w75eo (version 7).

Place the dataset in datasets/helmet/ with the train, valid, and test folders and data.yaml.

Classes: Helmet, No-Helmet, person

## Training
Training was done on Google Colab (Tesla T4 GPU) with Ultralytics YOLOv8n.

    python train.py

Result: mAP@0.5 = 0.60, Precision = 0.62, Recall = 0.60 on the validation set.

## Usage

Run detection on a video from the command line:

    python detect.py --video samples/test.mp4 --conf 0.25

Run the dashboard:

    streamlit run app.py

## Limitations
- Accuracy is moderate (mAP@0.5 = 0.60). Close-up shots and crowded scenes reduce reliability.
- The tracker can assign new IDs to the same rider, which can inflate the violation count.
- Trained on a small dataset with a short training schedule. Larger models and more epochs would improve results.
- Runs on CPU on Intel Mac, so processing is slow for long videos.

## Future Work
- Count a violation only after a track shows No-Helmet for several consecutive frames
- Train a larger model (YOLOv8s) for more epochs
- Add more violation types (triple riding, red-light jumping)

## Acknowledgements
- Dataset: [Roboflow Universe, naratipws](https://universe.roboflow.com/naratipws/motorcycle-helmet-w75eo)
- Models and tracking: [Ultralytics](https://github.com/ultralytics/ultralytics)