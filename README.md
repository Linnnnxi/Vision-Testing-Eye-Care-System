# Vision-Testing-Eye-Care-System
Final Year Project National College Ireland

Student: Linru Wang

Project Overview
AI-based vision testing and eye care system for preliminary vision screening and eye health awareness.

Planned Features
User Authentication
Visual Acuity Test
Colour Blindness Test
Astigmatism Test
Eye Health Monitoring
Computer Vision Analysis
AI Recommendation Engine
Test History Dashboard
Technologies
React
FastAPI
MySQL
OpenCV
MediaPipe
Cypress

## MediaPipe Face Detection Prototype

This prototype uses OpenCV and Google's MediaPipe BlazeFace
(short-range) model to detect faces in real-time webcam video.

### Model Download

The pretrained BlazeFace model is not included in this GitHub
repository and must be downloaded separately.

1. Visit the official Google MediaPipe Face Detector documentation:
   https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector

2. Find the BlazeFace (short-range) model.

3. Download the model from the official model page.

4. Save the downloaded model in the `prototype/` folder.

5. Ensure the model filename is:
   `blaze_face_short_range.tflite`

### Model Information

- Model: MediaPipe BlazeFace (Short-Range)
- Provider: Google / MediaPipe
- Licence: Apache License 2.0
- Purpose: Real-time face detection using a webcam

The model is used for academic research and development
as part of the Vision Testing Eye Care System project.

### Running the Prototype

Install the required Python libraries:

    python -m pip install opencv-python mediapipe

From the main project directory, run:

    python prototype/face_detection.py

The webcam will open and display a green bounding box
around detected faces.

Press `Q` to close the application.

### Current Limitations

This prototype detects faces only.

It does not currently detect detailed eye landmarks,
measure visual acuity, or diagnose eye conditions.
