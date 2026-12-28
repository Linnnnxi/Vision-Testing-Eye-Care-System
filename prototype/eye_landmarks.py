import cv2
import mediapipe as mp
import time
from pathlib import Path
from math import dist

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


def eye_aspect_ratio(eye):
    A = dist(eye[1], eye[5])
    B = dist(eye[2], eye[4])
    C = dist(eye[0], eye[3])

    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)


def get_eye_points(face_landmarks, indices, width, height):
    return [(
            face_landmarks[i].x * width,
            face_landmarks[i].y * height
            ) for i in indices]


BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
# Define the path to the face landmarker model file.
model_path = Path(__file__).parent / "face_landmarker.task"

# Check if the model file exists at the specified path. If not, raise a FileNotFoundError with a message indicating that the model file is missing.
if not model_path.exists():

    raise FileNotFoundError(
        f"Model file not found at {model_path}. Please ensure the model is present.")
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

# Initialize the webcam capture
cap = cv2.VideoCapture(0)
# Check if the webcam is opened successfully.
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

            if results.face_landmarks:
                face = results.face_landmarks[0]

                # Draw the six EAR landmarks around each eye
                for idx in RIGHT_EYE + LEFT_EYE:
                    landmark = face[idx]

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                # Get six points for each eye (right and left) from the detected face landmarks.
                right_eye = get_eye_points(face, RIGHT_EYE, width, height)
                left_eye = get_eye_points(face, LEFT_EYE, width, height)

                # Calculate EAR for both eyes
                right_ear = eye_aspect_ratio(right_eye)
                left_ear = eye_aspect_ratio(left_eye)

                average_ear = (right_ear + left_ear) / 2

                # Display the EAR values on the frame
                cv2.putText(frame, f"EAR: {average_ear:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("MediaPipe Eye Landmarks", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
