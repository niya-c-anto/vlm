from ultralytics import YOLO
import cv2

# Load YOLOv8-nano pretrained model
model = YOLO('yolov8n.pt')

# Open camera stream
cap = cv2.VideoCapture("http://192.168.1.121:8080/video")  # replace with your IP

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame)

    # Draw boxes
    annotated_frame = results[0].plot()

    cv2.imshow("Person Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
