import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
cap.set(cv2.CAP_PROP_FPS, 60)           # カメラFPSを60FPSに設定
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) # カメラ画像の横幅を1280に設定
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

points = []
is_pinching = False
COLORS = {
    1: (255, 220, 150),  # Sky
    2: (180, 255, 180),  # Mint
    3: (200, 180, 255),  # Lavender
}
color=1

with mp_hands.Hands(static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("カメラからの映像取得に失敗しました。")
            break

        frame = cv2.flip(frame, 1)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                label = handedness.classification[0].label

                lm = hand_landmarks.landmark
                h, w, _ = frame.shape

                # 手の位置
                wrist_x = int(lm[0].x * w)
                wrist_y = int(lm[0].y * h)

                # 中指の位置
                middle_x = int(lm[12].x * w)
                middle_y = int(lm[12].y * h)

                # 手の大きさ
                hand_size = ((wrist_x-middle_x)**2 + (wrist_y - middle_y)**2)**0.5

                # 人差し指の位置
                index_x = int(lm[8].x * w)
                index_y = int(lm[8].y * h)    

                # 中指の位置
                thumb_x = int(lm[4].x * w)
                thumb_y = int(lm[4].y * h)

                # Is_Pinching
                pinch_distance = ((thumb_x - index_x)**2 + (thumb_y - index_y)**2)**0.5

                # Is_Finger_Up
                thumb_up = lm[4].x > lm[2].x
                index_up = lm[8].y < lm[6].y
                middle_up = lm[12].y < lm[10].y
                ring_up = lm[16].y < lm[14].y
                little_up = lm[20].y < lm[18].y

                # テキスト描画用
                index_point = (index_x-100, index_y-25)
                thumb_point = (thumb_x-100, thumb_y-25)

                # 線描画位置
                output_point = (index_x, index_y)
                #(int((thumb_x + index_x)/2), int((thumb_y + index_y)/2))

                cv2.putText(frame, f"Index {index_point}, {label}", index_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)     
                cv2.putText(frame, f"Thumb {thumb_point}, {label}", thumb_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # 1のときcolor sky
                if index_up and not middle_up and not ring_up and not little_up and not thumb_up and label == "Left":
                    cv2.putText(frame, "color sky", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2) 
                    color = 1

                # 2のときcolor mint
                if index_up and middle_up and not ring_up and not little_up and not thumb_up and label == "Left":
                    cv2.putText(frame, "color mint", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2) 
                    color = 2

                # 3のときcolor lavender
                if index_up and middle_up and ring_up and not little_up and not thumb_up and label == "Left":
                    cv2.putText(frame, "color lavender", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2) 
                    color = 3

                # 5のときclear
                if index_up and middle_up and ring_up and little_up and thumb_up and label =="Left":
                    cv2.putText(frame, "Clear!", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2) 
                    points.clear()

                if label == "Right":
                    if  index_up:
                        cv2.putText(frame, "Painting!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                        points.append(((output_point), (color)))
                        is_pinching = True
                    else:
                        if is_pinching:
                            points.append(None)
                        is_pinching = False


        for i in range(len(points)-1):
            if points[i] is None:
                continue

            if points[i+1] is None:
                continue

            p1, c1 = points[i]
            p2, c2 = points[i+1]
            cv2.line(frame, p1, p2, COLORS[c1], 8)

        cv2.imshow("MediaPippe Hands", frame)

        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()