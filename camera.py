import cv2
from fer import FER
import numpy as np

class VideoCamera(object):
    def __init__(self):
        # Open the default camera with DirectShow (better for Windows)
        self.video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.video.isOpened():
            print("Error: Could not open video device.")
        else:
            print("Video device opened successfully.")
        
        # Initialize the emotion detector
        self.detector = FER(mtcnn=False)

    def __del__(self):
        self.video.release()

    def get_frame(self):
        success, image = self.video.read()
        if not success:
            print("Error: Failed to read frame from video device.")
            return None

        # Optimization: Resize frame for faster processing (optional, but good for CPU)
        # image = cv2.resize(image, (640, 480))

        try:
            # Detect emotions
            analysis = self.detector.detect_emotions(image)
            
            for result in analysis:
                (x, y, w, h) = result['box']
                emotions = result['emotions']
                # Get the dominant emotion
                dominant_emotion = max(emotions, key=emotions.get)
                score = emotions[dominant_emotion]

                # Draw rectangle around face
                cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Add text
                text = f"{dominant_emotion} ({score:.2f})"
                cv2.putText(image, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        except Exception as e:
            print(f"Error in detection: {e}")

        # Encode the frame in JPEG format
        ret, jpeg = cv2.imencode('.jpg', image)
        return jpeg.tobytes()
