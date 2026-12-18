import cv2
import pandas as pd
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("traffic2.mp4")

frame_id = 0
records = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    vehicle_count = 0
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
            vehicle_count += 1

    records.append({
        "frame": frame_id,
        "vehicle_count": vehicle_count
    })

    frame_id += 1

cap.release()

df = pd.DataFrame(records)
df.to_csv("traffic_counts.csv", index=False)

print("traffic_counts.csv generated successfully")