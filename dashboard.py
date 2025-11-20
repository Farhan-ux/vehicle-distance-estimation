import streamlit as st
import cv2
import numpy as np
import time
import sys
import torch
import io
import os # Added for potential temporary file cleanup
from collections import deque

# Attempt to import YOLO and handle the case where it might not be installed
try:
    from ultralytics import YOLO
except ImportError:
    st.error("The 'ultralytics' library is required. Please install it: pip install ultralytics")
    st.stop()

# --- 1. CONFIGURATION DATA ---
# Per-class real heights & focal multipliers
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

# --- 2. CORE LOGIC FUNCTION ---
def run_detection(source, model_path, base_focal, confidence, alert_distance, resize_width):
    """
    Main detection loop adapted for Streamlit.
    Processes the video source and yields frames and metrics.
    """
    st.session_state.running = True
    temp_file = None
    
    # 1. Device and Model Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        model = YOLO(model_path)
        model.to(device)
    except Exception as e:
        st.error(f"❌ Failed to load model '{model_path}': {e}")
        st.session_state.running = False
        return

    class_names = model.names
    
    # 2. Open Video Source
    if source == 'Webcam (0)':
        src = 0
    elif source == 'Upload Video File':
        # Handled outside this function via st.file_uploader
        pass 
    else: # IP Camera URL
        src = source

    try:
        if source == 'Upload Video File':
            # st.file_uploader provides a file-like object which cv2.VideoCapture cannot directly use.
            # We save it temporarily if it's a Streamlit UploadFile.
            if hasattr(st.session_state.uploaded_file, 'name'):
                # Use a temp directory or path that's likely writable
                temp_file = f"./{st.session_state.uploaded_file.name}"
                with open(temp_file, "wb") as f:
                    f.write(st.session_state.uploaded_file.getbuffer())
                cap = cv2.VideoCapture(temp_file)
            else:
                st.error("Please upload a file.")
                st.session_state.running = False
                return
        else:
            cap = cv2.VideoCapture(src)
            # Give time for IP camera or webcam to initialize
            time.sleep(1)

        if not cap.isOpened():
            st.error(f"❌ Cannot open source: {source}")
            
            if source != 0: # If it's not the webcam (0) that failed
                 st.markdown("⚠️ **Troubleshooting:** Check if the IP camera URL includes the correct stream path (e.g., `/video.mjpeg`) and any required authentication (`user:pass@`).")
            
            st.session_state.running = False
            return
            
        # 3. Streamlit Display Placeholders
        # The placeholders must be defined outside the loop to update them efficiently.
        video_placeholder = st.empty()
        metric_placeholder = st.empty()
        
        fps_buffer = deque(maxlen=10)
        last_time = time.time()
        
        # 4. Main Processing Loop
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                # If using a file, this usually means EOF
                if source == 'Upload Video File':
                     st.warning("Video file finished processing.")
                else:
                    st.warning("Video stream ended or lost frame. Stopping detection.")
                break

            original_h, original_w = frame.shape[:2]
            
            # 5. Resize Frame for faster inference (if requested)
            scale = 1.0
            small = frame.copy()
            if resize_width:
                scale = resize_width / original_w
                new_h = int(original_h * scale)
                small = cv2.resize(frame, (resize_width, new_h))

            # 6. YOLO inference
            results = model(small, conf=confidence, verbose=False)[0]
            
            # Metrics for this frame
            alerts_triggered = 0
            
            # 7. Process Detections
            for box in results.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                x1s, y1s, x2s, y2s = map(int, xyxy)
                cls_id = int(box.cls[0])
                score = float(box.conf[0])

                label = class_names.get(cls_id, str(cls_id))

                if label not in REAL_HEIGHTS:
                    continue

                # Scale back coordinates to original frame size
                x1 = int(x1s / scale)
                y1 = int(y1s / scale)
                x2 = int(x2s / scale)
                y2 = int(y2s / scale)

                pixel_height = max(1, y2 - y1)

                real_h = REAL_HEIGHTS[label]
                focal_adj = base_focal * FOCAL_MULTIPLIER.get(label, 1.0) # Use 1.0 if multiplier missing

                # Distance Estimation (PinHole Camera Model)
                dist_m = (focal_adj * real_h) / pixel_height
                dist_m = float(np.clip(dist_m, 0.2, 500)) # Clip to sane values

                # Draw and Alert
                is_alert = dist_m < alert_distance
                color = (0, 255, 0) if not is_alert else (0, 0, 255) # BGR: Green or Red
                
                if is_alert:
                    alerts_triggered += 1

                # Draw bounding box on the original frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw text
                text = f"{label} {dist_m:.1f}m ({score*100:.0f}%)"
                cv2.putText(frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            
            # 8. Calculate and Display FPS
            now = time.time()
            fps_buffer.append(1.0 / max(1e-6, (now - last_time)))
            last_time = now
            fps = sum(fps_buffer) / len(fps_buffer)
            
            cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)

            # 9. Update Streamlit Display
            
            # Convert BGR frame to RGB for Streamlit
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Update video placeholder
            video_placeholder.image(rgb_frame, channels="RGB", use_column_width=True)
            
            # Update metric dashboard
            metric_placeholder.metric(
                label="Alerts Breached", 
                value=f"{alerts_triggered} detected", 
                delta=f"Current FPS: {fps:.1f}", 
                delta_color=("inverse" if alerts_triggered > 0 else "off")
            )
            
            # Control display rate to avoid overwhelming the browser
            # time.sleep(0.01)

    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
        import traceback
        st.code(traceback.format_exc())
    
    finally:
        st.session_state.running = False
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        
        # Clean up temporary file if one was created
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except Exception:
                # Ignore clean-up errors
                pass
                
        st.info("Detection stream stopped.")


# --- 3. STREAMLIT UI ---

def main_ui():
    """Defines the Streamlit page layout and controls."""
    st.set_page_config(
        page_title="Real-time Vehicle Distance Monitor",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🚗 Real-time Vehicle Distance Monitoring")
    st.markdown("Use the sidebar to configure the video source and detection parameters.")
    
    # Initialize session state for running status and uploaded file
    if 'running' not in st.session_state:
        st.session_state.running = False
    if 'uploaded_file' not in st.session_state:
        st.session_state.uploaded_file = None

    # --- Sidebar Configuration ---
    st.sidebar.header("⚙️ Configuration")

    # --- 3.1 Source Selection ---
    st.sidebar.subheader("1. Video Source")
    source_options = ['Webcam (0)', 'Upload Video File', 'IP Camera URL']
    source_type = st.sidebar.selectbox("Select Source Type", source_options)
    
    source = None
    if source_type == 'Webcam (0)':
        source = 'Webcam (0)'
        st.sidebar.info("Ensure your webcam is enabled and available at index 0.")
    elif source_type == 'Upload Video File':
        uploaded_file = st.sidebar.file_uploader("Upload MP4/MOV File", type=['mp4', 'mov', 'avi'])
        st.session_state.uploaded_file = uploaded_file
        if uploaded_file is None:
            st.sidebar.warning("Please upload a video file to proceed.")
        else:
            source = 'Upload Video File'
    elif source_type == 'IP Camera URL':
        ip_url = st.sidebar.text_input("Enter IP Camera URL (e.g., http://user:pass@ip/video.mjpeg)")
        if ip_url:
            source = ip_url
        else:
            st.sidebar.warning("Please enter a valid IP camera URL.")

    # --- 3.2 Detection Parameters ---
    st.sidebar.subheader("2. Detection Parameters")
    
    model_path = st.sidebar.selectbox("YOLO Model", options=["yolov8n.pt", "yolov8s.pt"], index=0, 
                                      help="Smaller models (n) are faster, larger models (s) are more accurate.")
    
    confidence = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.60, step=0.05, 
                                   help="Minimum score for a detection to be considered valid.")
    
    resize_width = st.sidebar.slider("Inference Resize Width (px)", min_value=320, max_value=1280, value=640, step=32, 
                                     help="Resizes the frame before inference for speed. Original frame is used for display.")

    # --- 3.3 Distance & Alert Settings ---
    st.sidebar.subheader("3. Distance & Alert Settings")
    
    base_focal = st.sidebar.number_input("Focal Length (px)", value=500.0, step=10.0, 
                                         help="Camera's calculated focal length. Use the calibration tool below to find an accurate value.")
    
    alert_distance = st.sidebar.slider("Alert Distance Threshold (m)", min_value=1.0, max_value=20.0, value=5.0, step=0.5,
                                       help="Distance (in meters) below which a bounding box turns red and an alert is counted.")

    # --- 3.4 Calibration Tool ---
    st.sidebar.subheader("4. Focal Length Calibration")
    with st.sidebar.expander("Calibrate Focal Length"):
        st.markdown("Use a known object at a known distance in a calibration image.")
        real_h = st.number_input("Real Height of Object (m)", value=1.6, step=0.1)
        measured_px = st.number_input("Measured Pixel Height (px)", value=180.0, step=1.0)
        known_dist = st.number_input("Known Distance to Object (m)", value=10.0, step=0.5)

        if real_h > 0 and measured_px > 0 and known_dist > 0:
            calibrated_focal = (measured_px * known_dist) / real_h
            st.success(f"Calculated Focal Length: **{calibrated_focal:.2f} px**")
            st.info("Copy this value to the 'Focal Length' setting above.")


    # --- 4. START/STOP BUTTONS ---
    st.sidebar.markdown("---")
    
    col1, col2 = st.sidebar.columns(2)

    if not st.session_state.running:
        start_button = col1.button("▶️ Start Detection", type="primary", disabled=(source is None or (source == 'Upload Video File' and st.session_state.uploaded_file is None)))
        col2.button("⏹️ Stop Detection", disabled=True)
    else:
        start_button = col1.button("▶️ Start Detection", disabled=True)
        stop_button = col2.button("⏹️ Stop Detection", type="secondary")

        if stop_button:
            st.session_state.running = False
            st.rerun() # FIX: Changed from st.experimental_rerun()
            

    # --- 5. MAIN EXECUTION ---
    
    if start_button:
        # Check source validity again before starting
        if source == 'Upload Video File' and st.session_state.uploaded_file is None:
            st.error("Cannot start. Please upload a video file.")
        elif source == 'IP Camera URL' and not source.startswith('http'):
            st.error("Cannot start. Please enter a valid IP Camera URL.")
        else:
            # Start the detection loop
            st.session_state.running = True
            st.subheader("Live Feed & Distance Measurement")
            
            # The function handles all display updates via st.empty() placeholders
            run_detection(source, model_path, base_focal, confidence, alert_distance, resize_width)
            
            # After run_detection finishes (stream ended or manually stopped)
            st.session_state.running = False
            st.rerun() # FIX: Changed from st.experimental_rerun()

    if not st.session_state.running:
        st.subheader("Live Feed & Distance Measurement")
        st.info("Detection not running. Press 'Start Detection' on the sidebar to begin.")


if __name__ == "__main__":
    main_ui()