"""Model wrappers. Every predictor maps a BGR image to a (21, 2) array of pixel
coordinates, or an all-NaN array when no hand is detected."""
import cv2
import numpy as np


class MediaPipeHands:
    """Off-the-shelf baseline. NOTE: written against the classic
    `mediapipe.solutions.hands` API; adjust if your installed version differs.
    Joint order (wrist, then thumb to pinky, base to tip) is assumed to match
    FreiHAND, so verify that on a few images before trusting results."""

    def __init__(self, min_detection_confidence=0.3):
        import mediapipe as mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=1,
            min_detection_confidence=min_detection_confidence)

    def __call__(self, img):
        h, w = img.shape[:2]
        res = self._hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return np.full((21, 2), np.nan)
        lm = res.multi_hand_landmarks[0].landmark
        return np.array([[p.x * w, p.y * h] for p in lm])
