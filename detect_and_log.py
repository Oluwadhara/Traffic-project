from ultralytics import YOLO
import cv2
import csv

# Load YOLOv8 pre-trained model
model = YOLO("yolov8n.pt")

# Input video
video_path = "traffic.mp4"
cap = cv2.VideoCapture(video_path)

# Output CSV
csv_file = open("traffic_detection_metrics.csv", mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow([
    "frame_id",
    "vehicle_count",
    "avg_confidence",
    "min_confidence",
    "max_confidence"
])

frame_id = 0

# COCO vehicle class IDs
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.3, verbose=False)
    confidences = []

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if cls_id in VEHICLE_CLASSES:
                confidences.append(conf)

    vehicle_count = len(confidences)

    if vehicle_count > 0:
        avg_conf = sum(confidences) / vehicle_count
        min_conf = min(confidences)
        max_conf = max(confidences)
    else:
        avg_conf = min_conf = max_conf = 0.0

    csv_writer.writerow([
        frame_id,
        vehicle_count,
        round(avg_conf, 3),
        round(min_conf, 3),
        round(max_conf, 3)
    ])

    frame_id += 1

cap.release()
csv_file.close()

print("Detection metrics saved to traffic_detection_metrics.csv")