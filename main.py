import cv2
import mediapipe as mp
import pyautogui    


cap = cv2.VideoCapture(0)
#camera source is 0

while cap.isOpened():
    ret, frame = cap.read()

    if ret:
        #show
        cv2.imshow("img", frame)

        key = cv2.waitKey(1)
        if key == 27:
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()