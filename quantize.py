from ultralytics import YOLO

# Load original model
model = YOLO("yolov8n.pt")

# Export to ONNX (optimized format)
model.export(format="onnx", dynamic=True)

print("Quantized/optimized model exported successfully.")
