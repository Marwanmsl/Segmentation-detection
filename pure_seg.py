import cv2
import torch
import numpy as np
from transformers import SegformerImageProcessor
from transformers import SegformerForSemanticSegmentation

processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    inputs = processor(images=rgb, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    logits = torch.nn.functional.interpolate(
        logits,
        size=frame.shape[:2],
        mode="bilinear",
        align_corners=False
    )

    pred = logits.argmax(dim=1)[0].cpu().numpy()

    overlay = frame.copy()

    # ADE20K person class = 12
    person_mask = pred == 12
    overlay[person_mask] = [0, 255, 0]

    result = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

    cv2.imshow("Pure Semantic Segmentation", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()