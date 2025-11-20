#!/usr/bin/env python3
"""
veh2.py
A robust vehicle-distance measurement script using YOLOv8.
Supports: IP camera / webcam / video file | GPU if available | calibration mode
Usage examples:
  python3 veh2.py --source http://192.168.100.30:8080/video --focal-length 500
  python3 veh2.py --source car.mp4
  python3 veh2.py --calibrate --source calibration_frame.jpg --real-height 1.6 --measured-px 180
"""
import argparse
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
import sys
from collections import deque

# ---------------------------------------------------
# Helpers
# ---------------------------------------------------
def parse_source(src):
    try:
        return int(src)
    except:
        return src

# ---------------------------------------------------
# Main Application
# ---------------------------------------------------
def main(args):

    print("🚗 Vehicle Distance Estimator Starting...", flush=True)

    # Device selection
    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"
    print(f"⚙️ Device: {device}", flush=True)

    # Load YOLO model
    try:
        model = YOLO(args.model)
        model.to(device)
    except Exception as e:
        print(f"❌ Failed to load model: {e}", flush=True)
        sys.exit(1)

    class_names = model.names

    # ---------------------------------------------------
    # Per-class real heights & focal multipliers
    # ---------------------------------------------------
    REAL_HEIGHTS = {
        "car": 1.5,
        "truck": 3.0,
        "bus": 3.2,
        "motorcycle": 1.2,
        "person": 1.7
    }

    FOCAL_MULTIPLIER = {
        "car": 1.00,
        "truck": 0.55,
        "bus": 0.60,
        "motorcycle": 1.10,
        "person": 1.00
    }

    # Base focal length
    BASE_FOCAL = args.focal_length if args.focal_length else 500.0

    # ---------------------------------------------------
    # Calibration mode
    # ---------------------------------------------------
    if args.calibrate:
        if not args.real_height or not args.measured_px or not args.known_distance:
            print("⚠️ Calibration requires: --real-height --measured-px --known-distance", flush=True)
            sys.exit(1)

        focal = (args.measured_px * args.known_distance) / args.real_height
        print(f"🔧 Calibration Complete → Focal Length = {focal:.2f}px", flush=True)
        sys.exit(0)

    # ---------------------------------------------------
    # Open video source
    # ---------------------------------------------------
    src = parse_source(args.source)
    cap = cv2.VideoCapture(src)
    time.sleep(0.5)

    if not cap.isOpened():
        print(f"❌ Cannot open source: {args.source}", flush=True)
        sys.exit(1)

    print(f"📡 Source opened: {args.source}", flush=True)

    # Output writer
    writer = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v") if args.save_out else None

    fps_buffer = deque(maxlen=10)
    last_time = time.time()

    # ---------------------------------------------------
    # Main Loop
    # ---------------------------------------------------
    try:
        while True:

            ret, frame = cap.read()
            if not ret:
                print("⚠️ Lost frame, retrying...", flush=True)
                time.sleep(0.2)
                continue

            original_h, original_w = frame.shape[:2]

            # Resize for speed
            if args.resize_width:
                scale = args.resize_width / original_w
                new_h = int(original_h * scale)
                small = cv2.resize(frame, (args.resize_width, new_h))
            else:
                small = frame.copy()
                scale = 1.0
                new_h = original_h

            # YOLO inference
            results = model(small, conf=args.confidence, verbose=False)[0]

            for box in results.boxes:

                # Extract bounding box
                xyxy = box.xyxy[0].cpu().numpy()
                x1s, y1s, x2s, y2s = map(int, xyxy)
                cls_id = int(box.cls[0])
                score = float(box.conf[0])

                label = class_names.get(cls_id, str(cls_id))

                # Only measure supported classes
                if label not in REAL_HEIGHTS:
                    continue

                # Scale back to original frame
                x1 = int(x1s / scale)
                y1 = int(y1s / scale)
                x2 = int(x2s / scale)
                y2 = int(y2s / scale)

                pixel_height = max(1, y2 - y1)

                real_h = REAL_HEIGHTS[label]
                focal_adj = BASE_FOCAL * FOCAL_MULTIPLIER[label]

                dist_m = (focal_adj * real_h) / pixel_height
                dist_m = float(np.clip(dist_m, 0.2, 300))

                # Draw
                color = (0, 255, 0) if dist_m > args.alert_distance else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {dist_m:.1f}m",
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # FPS
            now = time.time()
            fps_buffer.append(1.0 / max(1e-6, (now - last_time)))
            last_time = now
            fps = sum(fps_buffer) / len(fps_buffer)
            cv2.putText(frame, f"FPS: {fps:.1f}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # Init writer
            if args.save_out and writer is None:
                writer = cv2.VideoWriter(args.save_out, fourcc, fps, (original_w, original_h))

            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Distance Estimator", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        pass

    finally:
        if writer:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
        print("👌 Clean exit.")

# ---------------------------------------------------
# CLI
# ---------------------------------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="0 | file.mp4 | IP URL")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--resize-width", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.6)
    parser.add_argument("--alert-distance", type=float, default=2.0)

    # Calibration
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--real-height", type=float)
    parser.add_argument("--measured-px", type=float)
    parser.add_argument("--known-distance", type=float)

    parser.add_argument("--focal-length", type=float, default=None)
    parser.add_argument("--save-out", type=str)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")

    args = parser.parse_args()

    main(args)

