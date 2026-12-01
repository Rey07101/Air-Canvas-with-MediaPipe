import cv2
import mediapipe as mp
import numpy as np

class AirCanvas():
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_hands = mp.solutions.hands

        self.cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        self.cap.set(cv2.CAP_PROP_FPS, 60)           # カメラFPSを60FPSに設定
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 400) # カメラ画像の横幅を1280に設定
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 300)

    def run(self):
        with self.mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
            while self.cap.isOpened():
                self.ret, self.frame = self.cap.read()
                if not self.ret:
                    print("カメラからの映像取得に失敗しました。")
                    break

                self.frame = cv2.flip(self.frame, 1)
                self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
                self.results = hands.process(self.frame)
                self.frame = cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)

                if self.results.multi_hand_landmarks:
                     for hand_landmarks, handedness in zip(self.results.multi_hand_landmarks, self.results.multi_handedness):
                        self.mp_drawing.draw_landmarks(self.frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                cv2.imshow("MediaPippe Hands", self.frame)

                if cv2.waitKey(5) & 0xFF == ord("q"):
                    break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AirCanvas()
    app.run()