import time
import cv2
from ultralytics import YOLO

video_path = "test_video.mp4"

def measure_speed(model_path, label):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        model(frame)
        frame_count += 1

    end_time = time.time()
    cap.release()

    total_time = end_time - start_time
    fps = frame_count / total_time

    print(f"{label} Model:")
    print(f"Frames processed: {frame_count}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"FPS: {fps:.2f}")
    print("-" * 30)

# Measure original model
measure_speed("yolov8n.pt", "Original")
measure_speed("yolov8n.onnx", "Optimized")
