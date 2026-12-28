import cv2
import mediapipe as mp
import time
from pathlib import Path


BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

model_path = Path(__file__).parent / "face_landmarker.task"

if not model_path.exists():
    raise FileNotFoundError(
        f"Model file not found at {model_path}. Please ensure the model is present.")
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")
try:
    with FaceLandmarker.create_from_options(options) as landmarker:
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
            # Perform face landmark detection on the frame.
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            height, width, _ = frame.shape

            #
            RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154,
                         155, 133, 173, 157, 158, 159, 160, 161, 246]
            LEFT_EYE = [362, 382, 381, 380, 374, 373, 390,
                        249, 263, 466, 388, 387, 386, 385, 384, 398]
            if results.face_landmarks:
                for face_landmarks in results.face_landmarks:
                    for idx in RIGHT_EYE:
                        x = int(face_landmarks[idx].x * width)
                        y = int(face_landmarks[idx].y * height)
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                    for idx in LEFT_EYE:
                        x = int(face_landmarks[idx].x * width)
                        y = int(face_landmarks[idx].y * height)
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
            cv2.imshow("MediaPipe Eye Landmarks", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
