import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import pyttsx3
import time
import winsound  # For producing beep sound on Windows
import threading

# Load pre-trained models
predictor_path = "C:\\Users\\User\\Desktop\\shape_predictor_68_face_landmarks.dat"
predictor = dlib.shape_predictor(predictor_path)
detector = dlib.get_frontal_face_detector()

# Initialize text-to-speech engine
engine = pyttsx3.init()


# Function to preprocess the image (improve contrast)
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return gray


# Function to calculate the Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear


# Define constants
EAR_THRESHOLD = 0.21
frame_counter = 0
drowsiness_score = 0

# Start video capture
cap = cv2.VideoCapture(0)  # Use 0 for webcam

# Create a named window with specific size
window_name = "Drowsiness Detection"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # Create resizable window
cv2.resizeWindow(window_name, 800, 600)  # Set initial size (width x height)

# Initialize a list for smoothing EAR values
ear_history = []

# State flags for audio alerts
alert_75_triggered = False

# Flashing alert state and thread control
flashing_alert_active = False
flash_thread = None


def flash_alert():
    global flashing_alert_active
    while flashing_alert_active:
        winsound.Beep(1500, 300)  # Beep sound at frequency of 1500 Hz for duration of 300 ms

        # Flash full screen white
        cv2.namedWindow("Alert", cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty("Alert", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        flash_frame = np.ones((1080, 1920, 3), dtype=np.uint8) * 255  # Create a white frame

        cv2.imshow("Alert", flash_frame)
        cv2.waitKey(500)  # Show flash for half a second

        # Restore original window size and properties after flashing briefly to avoid blocking the main loop.
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = preprocess_image(frame)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)
        landmarks_points = np.array([[p.x, p.y] for p in landmarks.parts()])

        left_eye = landmarks_points[36:42]
        right_eye = landmarks_points[42:48]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        # Smoothing EAR values over frames
        ear_history.append(avg_ear)

        if len(ear_history) > 10:  # Keep last 10 frames
            ear_history.pop(0)

        smoothed_ear = np.mean(ear_history)

        # Check if EAR is below the threshold
        if smoothed_ear < EAR_THRESHOLD:
            frame_counter += 1
            status = "DROWSY"
            drowsiness_score += 1  # Increment score when drowsy
            drowsiness_score = min(drowsiness_score, 100)  # Cap at 100

            # Trigger audio alerts based on drowsiness score
            if drowsiness_score >= 75 and not alert_75_triggered:
                engine.say("Wake Up.")
                engine.runAndWait()
                alert_75_triggered = True

            # Flash screen and beep sound if score exceeds 92
            if drowsiness_score > 92:
                if not flashing_alert_active:
                    flashing_alert_active = True

                    # Start continuous flashing in a separate thread
                    flash_thread = threading.Thread(target=flash_alert)
                    flash_thread.start()

        else:
            frame_counter = 0
            status = "AWAKE"
            drowsiness_score -= 1  # Decrement score when awake
            drowsiness_score = max(drowsiness_score, 0)  # Ensure it doesn't go below 0

            # Reset alerts when awake and score drops below thresholds
            if drowsiness_score < 75:
                alert_75_triggered = False

            if flashing_alert_active and drowsiness_score <= 92:
                flashing_alert_active = False
                flash_thread.join()  # Wait for the flash thread to finish

        # Draw eye regions and display status
        for (x, y) in left_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
        for (x, y) in right_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        cv2.putText(frame, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"Drowsiness Score: {drowsiness_score}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
        cv2.putText(frame, f"Avg EAR: {smoothed_ear:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Show the result frame in the named window
    cv2.imshow(window_name, frame)

    # Break loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources and clean up threads if needed.
cap.release()
cv2.destroyAllWindows()
# cap = cv2.VideoCapture(0)
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     # Face detection and processing here
#     cv2.imshow("Driver Drowsiness Detection", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
# cap.release()
# cv2.destroyAllWindows()
# C:\\Users\\User\Desktop\shape_predictor_68_face_landmarks.dat
#  C:\\Users\\User\Downloads\haarcascade_frontalface_alt.xml
# "C:\\Users\\User\PycharmProjects\DriverDrowsinessP\\test1.jpg"

# import cv2
# import dlib
# import numpy as np
# from scipy.spatial import distance
# import pyttsx3
# import threading
# import time
#
#
# class DrowsinessDetector:
#     def __init__(self, predictor_path):
#         try:
#             # Load face detection and landmark prediction models
#             self.detector = dlib.get_frontal_face_detector()
#             self.predictor = dlib.shape_predictor(predictor_path)
#
#             # Initialize text-to-speech engine
#             self.engine = pyttsx3.init()
#
#             # Configurable parameters
#             self.EAR_THRESHOLD = 0.21
#             self.MAR_THRESHOLD = 0.50  # Adjusted for more sensitive yawning detection
#             self.FRAME_CHECK_INTERVAL = 3
#
#             # Tracking variables
#             self.drowsiness_score = 0
#             self.frame_counter = 0
#             self.ear_history = []
#             self.mar_history = []
#             self.yawning_detected = False
#             self.yawning_duration = 0
#         except Exception as e:
#             print(f"Initialization Error: {e}")
#             raise
#
#     def eye_aspect_ratio(self, eye):
#         """Calculate Eye Aspect Ratio"""
#         try:
#             A = distance.euclidean(eye[1], eye[5])
#             B = distance.euclidean(eye[2], eye[4])
#             C = distance.euclidean(eye[0], eye[3])
#             ear = (A + B) / (2.0 * C)
#
#             # Convert to percentage (0-100)
#             ear_percentage = min(max(ear * 100, 0), 100)
#             return ear_percentage
#         except Exception as e:
#             print(f"EAR Calculation Error: {e}")
#             return 0.0
#
#     def mouth_aspect_ratio(self, mouth):
#         """Calculate Mouth Aspect Ratio with enhanced sensitivity"""
#         try:
#             # More comprehensive mouth landmark calculations
#             # Use multiple points for more accurate mouth opening detection
#             top_lip = np.array([mouth[2], mouth[3], mouth[4], mouth[5]])
#             bottom_lip = np.array([mouth[8], mouth[9], mouth[10], mouth[11]])
#
#             # Calculate vertical and horizontal mouth openness
#             vertical_dist = np.mean([distance.euclidean(top_lip[i], bottom_lip[i]) for i in range(4)])
#             horizontal_dist = distance.euclidean(mouth[0], mouth[6])
#
#             # Calculate ratio and convert to percentage
#             mar = vertical_dist / horizontal_dist if horizontal_dist != 0 else 0
#             mar_percentage = min(max(mar * 100, 0), 100)
#
#             return mar_percentage
#         except Exception as e:
#             print(f"MAR Calculation Error: {e}")
#             return 0.0
#
#     def sound_alarm(self, message):
#         """Threaded alarm function"""
#         try:
#             self.engine.say(message)
#             self.engine.runAndWait()
#         except Exception as e:
#             print(f"Alarm Error: {e}")
#
#     def detect_drowsiness(self, frame):
#         """Main drowsiness detection logic"""
#         result_frame = frame.copy()
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         gray = cv2.equalizeHist(gray)
#
#         try:
#             # Detect faces with multiple attempts for external webcams
#             faces = []
#             pyramid_attempts = [1.01, 1.05, 1.1]
#             for scale in pyramid_attempts:
#                 faces = self.detector(gray, int(scale))
#                 if len(faces) > 0:
#                     break
#
#             if len(faces) == 0:
#                 cv2.putText(result_frame, "No Face Detected", (10, 30),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#                 return result_frame
#
#             # Process first detected face
#             face = faces[0]
#             landmarks = self.predictor(gray, face)
#             landmarks_np = np.array([(p.x, p.y) for p in landmarks.parts()])
#
#             # Extract regions
#             left_eye_region = landmarks_np[36:42]
#             right_eye_region = landmarks_np[42:48]
#             mouth_region = landmarks_np[48:68]
#
#             # Calculate ratios
#             left_ear = self.eye_aspect_ratio(left_eye_region)
#             right_ear = self.eye_aspect_ratio(right_eye_region)
#             avg_ear = (left_ear + right_ear) / 2.0
#
#             mouth_mar = self.mouth_aspect_ratio(mouth_region)
#
#             # Smooth EAR and MAR calculations
#             self.ear_history.append(avg_ear)
#             self.mar_history.append(mouth_mar)
#
#             if len(self.ear_history) > 10:
#                 self.ear_history.pop(0)
#             if len(self.mar_history) > 10:
#                 self.mar_history.pop(0)
#
#             smoothed_ear = np.mean(self.ear_history) if self.ear_history else 0
#             smoothed_mar = np.mean(self.mar_history) if self.mar_history else 0
#
#             # Drowsiness detection logic
#             if smoothed_ear < 30:  # Adjusted threshold
#                 self.drowsiness_score += 2
#                 self.drowsiness_score = min(self.drowsiness_score, 100)
#
#                 if self.drowsiness_score > 75:
#                     # Threaded alarm
#                     threading.Thread(target=self.sound_alarm,
#                                      args=("Wake up! You are drowsy!",),
#                                      daemon=True).start()
#
#                     # Visual alert
#                     cv2.rectangle(result_frame, (0, 0),
#                                   (result_frame.shape[1], result_frame.shape[0]),
#                                   (0, 0, 255), 10)
#             else:
#                 self.drowsiness_score = max(0, self.drowsiness_score - 1)
#
#             # Enhanced Yawning Detection
#             if smoothed_mar > 50:  # More sensitive threshold
#                 self.yawning_duration += 1
#                 if not self.yawning_detected and self.yawning_duration > 5:
#                     self.yawning_detected = True
#                     # Threaded alarm for yawning
#                     threading.Thread(target=self.sound_alarm,
#                                      args=("Please avoid yawning while driving.",),
#                                      daemon=True).start()
#             else:
#                 self.yawning_detected = False
#                 self.yawning_duration = 0
#
#             # Visualization
#             status_color = (0, 255, 0) if smoothed_ear >= 30 else (0, 0, 255)
#
#             # Display information
#             cv2.putText(result_frame,
#                         f"Status: {'AWAKE' if smoothed_ear >= 30 else 'DROWSY'}",
#                         (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
#
#             cv2.putText(result_frame,
#                         f"Eye Openness: {smoothed_ear:.0f}%",
#                         (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#
#             cv2.putText(result_frame,
#                         f"Drowsiness Score: {self.drowsiness_score}",
#                         (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#
#             cv2.putText(result_frame,
#                         f"Mouth Openness: {smoothed_mar:.0f}%",
#                         (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#
#             # Optional: Draw facial landmarks for debugging
#             for (x, y) in landmarks_np:
#                 cv2.circle(result_frame, (x, y), 2, (255, 255, 255), -1)
#
#         except Exception as e:
#             cv2.putText(result_frame, f"Error: {str(e)}", (10, 30),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#             print(f"Detection Error: {e}")
#
#         return result_frame
#
#
# def main():
#     # Path to dlib facial landmark predictor
#     predictor_path = "C:\\Users\\User\\Desktop\\shape_predictor_68_face_landmarks.dat"
#
#     try:
#         # Initialize detector
#         detector = DrowsinessDetector(predictor_path)
#
#         # Try multiple video capture devices
#         webcam_indices = [0, 1, 2, 3]  # Common external webcam indices
#         cap = None
#
#         for index in webcam_indices:
#             cap = cv2.VideoCapture(index)
#             if cap.isOpened():
#                 print(f"Successfully opened webcam at index {index}")
#                 break
#             cap.release()
#
#         if cap is None or not cap.isOpened():
#             print("Could not open any webcam. Please check your camera connections.")
#             return
#
#         # Set camera properties for better performance
#         cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
#
#         # Create window
#         cv2.namedWindow("Drowsiness Detection", cv2.WINDOW_NORMAL)
#         cv2.resizeWindow("Drowsiness Detection", 800, 600)
#
#         while True:
#             # Read frame
#             ret, frame = cap.read()
#             if not ret:
#                 print("Failed to capture frame")
#                 break
#
#             # Process frame
#             processed_frame = detector.detect_drowsiness(frame)
#
#             # Display
#             cv2.imshow("Drowsiness Detection", processed_frame)
#
#             # Exit on 'q' key
#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 break
#
#     except Exception as e:
#         print(f"Main Execution Error: {e}")
#     finally:
#         # Cleanup
#         cv2.destroyAllWindows()
#         if cap:
#             cap.release()
#
#
# if __name__ == "__main__":
#     main()

