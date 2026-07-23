# Vehicle Distance Estimation

[![YOLOv8](https://img.shields.io/badge/YOLOv8-Real_Time-blue?style=flat-square)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python&logoColor=white)](https://python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

Real-time vehicle distance estimation system using YOLOv8 object detection and pinhole camera model. Estimates distance to vehicles from a webcam, video file, or IP camera stream.

## Features

- **Real-time Distance Estimation** — Pinhole camera model with per-class calibration
- **Multi-source Input** — Webcam, video files (MP4/MOV/AVI), or IP camera streams
- **Alert System** — Configurable proximity alerts with color-coded bounding boxes
- **Built-in Calibration** — Focal length calibration tool for accurate measurements
- **Two Model Options** — YOLOv8n (faster) and YOLOv8s (more accurate)
- **FPS Counter** — Real-time performance monitoring

## How It Works

Distance is estimated using the pinhole camera model:

```
distance = (focal_length * real_height) / pixel_height
```

Each vehicle class (car, truck, bus, motorcycle, person) has its own real-world height and focal multiplier for improved accuracy.

## Installation

```bash
git clone https://github.com/Farhan-ux/vehicle-distance-estimation.git
cd vehicle-distance-estimation
pip install -r requirements.txt
```

## Usage

```bash
streamlit run dashboard.py
```

1. Select video source in the sidebar (Webcam, Video File, or IP Camera)
2. Configure detection parameters and alert threshold
3. Click "Start Detection"
4. Use the calibration tool to fine-tune focal length for your camera

## Folder Structure

```
vehicle-distance-estimation/
├── dashboard.py        # Main Streamlit dashboard
├── yolov8n.pt          # YOLOv8 nano model
├── yolov8s.pt          # YOLOv8 small model
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Requirements

- Python 3.8+
- ultralytics >= 8.0.0
- opencv-python >= 4.8.0
- streamlit >= 1.28.0
- torch >= 2.0.0
- numpy >= 2.0.0

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Farhan** — [GitHub](https://github.com/Farhan-ux)
