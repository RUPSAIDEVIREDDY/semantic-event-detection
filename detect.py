import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture("test_video.mp4")

# Make window resizable
cv2.namedWindow("Event Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Event Detection", 900, 600)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Run detection
    results = model(frame)[0]

    person_count = 0
    vehicle_count = 0

    for box in results.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]

        # Count persons
        if label == "person":
            person_count += 1

        # Count vehicles
        if label in ["car", "bus", "truck", "motorcycle"]:
            vehicle_count += 1

    # Event logic
    event_text = ""

    if person_count >= 5:
        event_text = "Crowded Scene"

    elif person_count > 0:
        event_text = "Person Detected"

    elif vehicle_count > 0:
        event_text = "Vehicle Detected"

    # Draw detection boxes
    annotated_frame = results.plot()

    # Show event text
    if event_text:
        cv2.putText(
            annotated_frame,
            event_text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

    cv2.imshow("Event Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
