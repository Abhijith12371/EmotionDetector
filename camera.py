import cv2
from fer import FER
import threading
import time

class VideoCamera(object):
    def __init__(self):
        # Open the default camera with DirectShow (better for Windows)
        self.video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.video.isOpened():
            print("Error: Could not open video device.")
        else:
            print("Video device opened successfully.")
        
        # Revert to Haar Cascades (mtcnn=False) for stability on Windows
        # MTCNN can sometimes cause connection resets due to high resource usage
        self.detector = FER(mtcnn=False)
        
        self.frame = None
        self.processed_frame = None
        self.running = True
        
        # Start a background thread to capture and process frames
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def __del__(self):
        self.running = False
        if self.video.isOpened():
            self.video.release()

    def _capture_loop(self):
        while self.running:
            success, image = self.video.read()
            if not success:
                time.sleep(0.01)
                continue

            # Process every 2nd or 3rd frame if MTCNN is too slow
            # For now, let's try to process as much as possible
            try:
                # Detect emotions
                analysis = self.detector.detect_emotions(image)
                
                for result in analysis:
                    (x, y, w, h) = result['box']
                    emotions = result['emotions']
                    dominant_emotion = max(emotions, key=emotions.get)
                    score = emotions[dominant_emotion]

                    cv2.rectangle(image, (x, y), (x+w, y+h), (74, 222, 128), 2) # Green color matching UI
                    text = f"{dominant_emotion} ({score:.2f})"
                    cv2.putText(image, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (74, 222, 128), 2)
            except Exception as e:
                print(f"Error in detection: {e}")

            # Encode frame
            ret, jpeg = cv2.imencode('.jpg', image)
            if ret:
                self.processed_frame = jpeg.tobytes()
            
            # Small sleep to yield to other threads
            time.sleep(0.001)

    def get_frame(self):
        # Return the last processed frame, or wait if None
        return self.processed_frame

