import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("yoloe-11l-seg.pt")

# Open the camera
cap = cv2.VideoCapture(0)

# Define your specific prompts that you want to bake into the model
#names = ["arm up", "arm vertical", "hands up"]
names = ["person"]
# Set the classes and get text embeddings BEFORE export
model.set_classes(names, model.get_text_pe(names))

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
    print('results:', results[0].names)
    annotated_frame = results[0].plot(boxes=True, masks=False)

    cv2.imshow("YOLOE Detection", annotated_frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
