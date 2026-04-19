import cv2
from datetime import datetime

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def mark_attendance():
    with open("attendance.csv", "a+") as f:
        now = datetime.now()
        time = now.strftime("%H:%M:%S")
        f.write(f"FaceDetected,{time}\n")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, "Face Detected", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        mark_attendance()

    cv2.imshow("Face Detection Attendance", frame)

    # 👇 IMPORTANT FIX
    key = cv2.waitKey(1) & 0xFF

    if key == 27:   # ESC key
        print("ESC pressed, closing...")
        break
    elif key == ord('q'):   # press 'q' also works
        print("Q pressed, closing...")
        break

cap.release()
cv2.destroyAllWindows()