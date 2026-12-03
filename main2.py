import cv2
import mediapipe as mp
import numpy as np

class FingerPoint():
    
    def __init__(self, name, x, y):
        self.name = name
        self.x = x
        self.y = y

    def __repr__(self):
        return f"{self.name}: {self.x} {self.y}"

    def pixel(self, frame):
        h, w, _ = frame.shape
        return (int(self.x*w),int(self.y*h))

    def distance(self, other):
        pass

class AirCanvas():
    def __init__(self):

        self.points = {
                "wrist": 0,
                "thumb": 4,
                "index": 8,
                "middle": 12,
                "ring": 16,
                "little": 20
            }
        
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_hands = mp.solutions.hands

        self.cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        self.cap.set(cv2.CAP_PROP_FPS, 60)           # カメラFPSを60FPSに設定
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) # カメラ画像の横幅を1280に設定
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def detect(self):
        self.frame = cv2.flip(self.frame, 1)
        self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(self.frame)
        self.frame = cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)
        return self.frame, self.results

    def draw_rectangle(self):
        pass


    def run(self):
        with self.mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5) as self.hands:
            while self.cap.isOpened():
                self.ret, self.frame = self.cap.read()
                if not self.ret:
                    print("カメラからの映像取得に失敗しました。")
                    break

                # Detect hands
                self.frame, self.results = self.detect()

                # Process in detecting
                if self.results.multi_hand_landmarks:
                    self.hands_land = {
                        "Left": {},
                        "Right": {}
                    }
                    

                    for hand_landmarks, handedness in zip(self.results.multi_hand_landmarks, self.results.multi_handedness):
                        
                        self.mp_drawing.draw_landmarks(self.frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                        self.label = handedness.classification[0].label
                        self.lm = hand_landmarks.landmark

                        hand_dict = {}

                        for name, idx in self.points.items():
                            hand_dict[name] = FingerPoint(name, self.lm[idx].x, self.lm[idx].y)
                        self.hands_land[self.label] = hand_dict

                        #middle_x, middle_y = self.hands_land[self.label]["middle"].pixel(self.frame)
                        #wrist_x, wrist_y = self.hands_land[self.label]["wrist"].pixel(self.frame)
                        #left_hand_size = ((int(wrist_x-middle_x))**2 + (int(wrist_y-middle_y))**2)**0.5
                        cv2.putText(self.frame, f"Index {self.hands_land[self.label]['index'].pixel(self.frame)}, {self.label}", self.hands_land[self.label]["index"].pixel(self.frame), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                        if self.hands_land["Left"] and self.hands_land["Right"]:
                            pts = np.array([list(self.hands_land["Left"]["index"].pixel(self.frame)), list(self.hands_land["Left"]["thumb"].pixel(self.frame)), list(self.hands_land["Right"]["thumb"].pixel(self.frame)), list(self.hands_land["Right"]["index"].pixel(self.frame))], np.int32)
                            pts = pts.reshape((-1,1,2))
                            overlay = self.frame.copy()
                            cv2.fillPoly(self.frame, [pts], (0, 0, 255))
                            alpha = 0.5
                            cv2.addWeighted(overlay, alpha, self.frame, 1-alpha, 0, self.frame)

                        

                cv2.imshow("MediaPippe Hands", self.frame)

                if cv2.waitKey(5) & 0xFF == ord("q"):
                    break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AirCanvas()
    app.run()