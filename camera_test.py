import cv2

url = "http://192.168.1.121:8080/video"  # replace PHONE_IP

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("❌ Cannot open camera stream")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    cv2.imshow("Cafe Entrance Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
