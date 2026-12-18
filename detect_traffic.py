from ultralytics import YOLO
import cv2
import pandas as pd

model = YOLO("yolov8n.pt")  # lightweight, fast

video_path = "traffic2.mp4"
cap = cv2.VideoCapture(video_path)

data = []
frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    if frame_id % 5 != 0:  # process every 5th frame (speed)
        continue

    results = model(frame, conf=0.4, verbose=False)

    vehicle_count = 0
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                vehicle_count += 1

    
    if frame_id == 500:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection3.png", annotated)

    if frame_id == 550:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection4.png", annotated)
    
    if frame_id == 600:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection5.png", annotated)

    if frame_id == 650:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection6.png", annotated)

    if frame_id == 700:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection7.png", annotated)

    if frame_id == 750:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection8.png", annotated)

    if frame_id == 850:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection9.png", annotated)

    if frame_id == 950:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection10.png", annotated)

    if frame_id == 1050:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection11.png", annotated)

    if frame_id == 1150:
        annotated = results[0].plot()
        cv2.imwrite("sample_detection12.png", annotated)

    data.append({
        "frame": frame_id,
        "vehicle_count": vehicle_count
    })

cap.release()

df = pd.DataFrame(data)
df.to_csv("traffic_data.csv", index=False)

print("Detection complete. Data saved.")