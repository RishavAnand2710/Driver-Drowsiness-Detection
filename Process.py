import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import screeninfo

# Load pre-trained models
predictor_path = "C:\\Users\\User\\Desktop\\shape_predictor_68_face_landmarks.dat"
predictor = dlib.shape_predictor(predictor_path)
detector = dlib.get_frontal_face_detector()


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
# Load the input image
image_path = "C:\\Users\\User\\PycharmProjects\\DriverDrowsinessP\\images.jpg"
image = cv2.imread(image_path)
gray = preprocess_image(image)


faces = detector(gray)


for face in faces:
    landmarks = predictor(gray, face)
    landmarks_points = np.array([[p.x, p.y] for p in landmarks.parts()])

    left_eye = landmarks_points[36:42]
    right_eye = landmarks_points[42:48]
    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    avg_ear = (left_ear + right_ear) / 2.0


    print(f"Left EAR: {left_ear:.2f}, Right EAR: {right_ear:.2f}, Avg EAR: {avg_ear:.2f}")


    if avg_ear < EAR_THRESHOLD:
        frame_counter += 1
        status = "SLEEPY"
        drowsiness_score = 100
    else:
        frame_counter = 0
        status = "AWAKE"
        drowsiness_score = int((1 - avg_ear / EAR_THRESHOLD) * 100)
    for (x, y) in left_eye:
        cv2.circle(image, (x, y), 2, (0, 255, 0), -1)
    for (x, y) in right_eye:
        cv2.circle(image, (x, y), 2, (0, 255, 0), -1)

    cv2.putText(image, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(image, f"Drowsiness Score: {drowsiness_score}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255),
                2)


scale_percent = 80
width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
resized_image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

screen_width = screeninfo.get_monitors()[0].width
screen_height = screeninfo.get_monitors()[0].height

# Calculate new dimensions based on desired percentage of screen size
new_width = int(screen_width * 0.4)
new_height = int(screen_height * 0.4)

# Create a named window and set it to normal size with specific dimensions
cv2.namedWindow("Drowsiness Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Drowsiness Detection", new_width, new_height)

# Show the result in a resizable window with specified dimensions
cv2.imshow("Drowsiness Detection", resized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Optionally save the output
output_path = "output_with_drowsiness.jpg"
cv2.imwrite(output_path, image)