import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("yoloe-11m-seg-pf.pt")

# Open the camera
cap = cv2.VideoCapture(0)



if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Predict on the current frame
    results = model.predict(frame, save=False, show_conf=True)
    #print('results:', results[0].names)

    annotated_frame = results[0].plot(boxes=True, masks=False)

    cv2.imshow("YOLOE Detection", annotated_frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()

