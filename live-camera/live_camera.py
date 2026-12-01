import cv2
import numpy as np 
import time
from ultralytics import YOLO 
from pathlib import Path

W, H = 640, 480 #frame width & height 
CONF = 0.35 # confidence threshold, from the F1-confidence curve

ROOT = Path(__file__).resolve().parent.parent        
model = YOLO(ROOT / "approach_a" / "weights" / "best.pt")

cap = cv2.VideoCapture(0)
if not cap.isOpened(): 
    print("Error: cannot access the camera.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

while True: 
    ret, frame = cap.read() # grabs one frame
    if not ret: 
        break

    start = time.time()
    results = model.predict(frame, conf=CONF, verbose=False)
    result = results[0]
    annotated = result.plot()
    fps = 1 / (time.time() - start)

    # show FPS, and a message when no tomato is found 
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if len(result.boxes) == 0:
        cv2.putText(annotated, "No supported crop detected", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    cv2.imshow('Crop Maturity Detection', annotated)

    c= cv2.waitKey(1)
    if c == 27: 
        break

cap.release()
cv2.destroyAllWindows()
