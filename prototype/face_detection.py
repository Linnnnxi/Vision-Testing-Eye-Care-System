import cv2
import mediapipe as mp
import time
from pathlib import Path

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode = mp.tasks.vision.RunningMode

model_path = Path(__file__).parent / "blaze_face_short_range.tflite"

if not model_path.exists():
    raise FileNotFoundError(
        f"Model file not found at {model_path}. Please ensure the model is present.")

options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.VIDEO,
    min_detection_confidence=0.5
)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

try:
    with FaceDetector.create_from_options(options) as detector:

        start_time = time.monotonic()
        last_timestamp_ms = -1

        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to grab frame")
                break

            # Convert the BGR frame to RGB as MediaPipe expects RGB input.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Create a MediaPipe Image from the RGB frame.
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            # Get the current timestamp in milliseconds since the start of the program.
            timestamp_ms = max(
                int((time.monotonic() - start_time) * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            # Perform face detection on the frame.
            results = detector.detect_for_video(mp_image, timestamp_ms)

            height, width, _ = frame.shape

            for detection in results.detections:
                bbox = detection.bounding_box
                x = bbox.origin_x
                y = bbox.origin_y
                width = bbox.width
                height = bbox.height

                cv2.rectangle(frame, (x, y), (x + width,
                              y + height), (0, 255, 0), 2)

            # Display the frame with detections.
            cv2.imshow('MediaPipe Face Detection', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
