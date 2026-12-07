import cv2
import mediapipe as mp
from mediapipe.tasks import python
import pyautogui 
import numpy as np   

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing_styles = mp.tasks.vision.drawing_styles

def draw_landmarks(img, detection_results):
    img_copy = np.copy(img)

    for hand_landmarks in detection_results.hand_landmarks:
        mp_drawing.draw_landmarks(img_copy, 
                                  hand_landmarks,
                                  mp_hands.HAND_CONNECTIONS,
                                  mp_drawing_styles.get_default_hand_landmarks_style(),
                                  mp_drawing_styles.get_default_hand_connections_style()
                                )

        h, w, _ = img_copy.shape
        xs = [lm.x * w for lm in hand_landmarks]
        ys = [lm.y * h for lm in hand_landmarks]

        pad = 20
        x_min, x_max = int(min(xs)) - pad, int(max(xs)) + pad
        y_min, y_max = int(min(ys)) - pad, int(max(ys)) + pad

        cv2.rectangle(img_copy, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)


        index_tip = hand_landmarks[8].y
        index_pip = hand_landmarks[6].y
        if index_tip < index_pip:
            pyautogui.press("volumeup")
        if index_tip > index_pip:
            pyautogui.press("volumedown")


    return img_copy

def detect_hands(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) #bgr to rgb
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) #convert to mediapipe image
    detection_result = detector.detect(img) #detect hands/landmarks
    drawn_image = draw_landmarks(img.numpy_view(), detection_result) #draw landmarks
    return cv2.cvtColor(drawn_image, cv2.COLOR_RGB2BGR) #convert back to bgr

cap = cv2.VideoCapture(0)
#camera source is 0

while cap.isOpened():
    ret, frame = cap.read()
    #ret is a boolean indicating if the frame was read correctly

    if ret:
        #show
        img = detect_hands(frame)
        cv2.imshow("img", img)

        key = cv2.waitKey(1)
        if key == 27:
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()