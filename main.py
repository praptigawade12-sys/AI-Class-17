import cv2
import time
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SCROLL_SPEED = 300
SCROLL_DELAY = 1
CAM_WIDTH, CAM_HEIGHT = 640, 480

# Load hand model
#base_options = python.BaseOptions(model_asset_path=mp.__path__[0] + '/modules/hand_landmarker/hand_landmarker.task')
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)


def detect_gesture(hand_landmarks, handedness):
    fingers = []

    tips = [8, 12, 16, 20]  # index, middle, ring, pinky tips

    for tip in tips:
        if hand_landmarks[tip].y < hand_landmarks[tip - 2].y:
            fingers.append(1)

    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]

    if (handedness == "Right" and thumb_tip.x > thumb_ip.x) or \
       (handedness == "Left" and thumb_tip.x < thumb_ip.x):
        fingers.append(1)

    if sum(fingers) == 5:
        return "scroll_up"
    elif len(fingers) == 0:
        return "scroll_down"
    return "None"


cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

last_scroll = 0
p_time = 0

print("Gesture Scroll Control Active")
print("Open palm  : Scroll up")
print("Fist       : Scroll down")
print("Press 'q' to exit")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    gesture, handedness = "None", "Unknown"

    if result.hand_landmarks:
        for landmarks, hand_info in zip(result.hand_landmarks, result.handedness):
            handedness = hand_info[0].category_name
            gesture = detect_gesture(landmarks, handedness)

            # Draw landmarks
            for lm in landmarks:
                x, y = int(lm.x * CAM_WIDTH), int(lm.y * CAM_HEIGHT)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            if (time.time() - last_scroll) > SCROLL_DELAY:
                if gesture == "scroll_up":
                    pyautogui.scroll(SCROLL_SPEED)
                elif gesture == "scroll_down":
                    pyautogui.scroll(-SCROLL_SPEED)
                last_scroll = time.time()

    fps = 1 / (time.time() - p_time) if p_time else 0
    p_time = time.time()

    cv2.putText(frame, f"FPS: {int(fps)} | Hand: {handedness} | Gesture: {gesture}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()