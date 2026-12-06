import cv2
from ultralytics import YOLO
import numpy as np

# Load segmentation model
model = YOLO("yolov8n-seg.pt")

cap = cv2.VideoCapture("People Walking Free Stock Footage, Royalty-Free No Copyright Content.publer.com.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect person and cell phone
    results = model(frame, classes=[0, 67])

    annotated = frame.copy()

    for result in results:
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes

            for mask, box in zip(masks, boxes):
                conf = float(box.conf)

                if conf < 0.5:
                    continue

                cls = int(box.cls[0])
                label = model.names[cls]

                # Resize mask
                mask = cv2.resize(
                    mask,
                    (frame.shape[1], frame.shape[0])
                )

                binary = mask > 0.5

                # Different colors
                if cls == 0:  # Person
                    color = np.array([0, 255, 0])  # Green
                elif cls == 67:  # Cell phone
                    color = np.array([0, 0, 255])  # Red
                else:
                    color = np.array([255, 0, 0])

                # Segmentation overlay
                annotated[binary] = (
                    0.6 * annotated[binary]
                    + 0.4 * color
                ).astype(np.uint8)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color.tolist(),
                    2,
                )

                cv2.putText(
                    annotated,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color.tolist(),
                    2,
                )

    cv2.imshow("YOLOv8 Segmentation", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()