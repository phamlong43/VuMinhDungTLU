# hand_detection.py
import cv2
import mediapipe as mp
import math
from collections import deque

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Hàm tính khoảng cách giữa 2 điểm
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

# Hàm xác định ngón đang giơ (simple rule-based)
def fingers_up(hand_landmarks, handedness='Right'):
    
    """
    hand_landmarks: list of 21 (x,y) coordinates normalized (0..1)
    handedness: 'Right' or 'Left' (MediaPipe trả về label)
    Trả về: list 5 phần tử (thumb..pinky) True nếu ngón "up"
    """
    # landmark index: tip: 4,8,12,16,20  ; pip: 3,6,10,14,18
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    fingers = []
    # Thumb: so sánh theo trục x (vì thumb hướng ngang)
    # Với tay phải: nếu tip.x < ip.x => ngón cái mở (tùy orientation camera mirror)
    # Với tay trái: điều ngược lại
    thumb_tip = hand_landmarks[tips[0]]
    thumb_ip = hand_landmarks[pips[0]]
    if handedness == 'Right':
        fingers.append( thumb_tip[0] < thumb_ip[0] )
    else:
        fingers.append( thumb_tip[0] > thumb_ip[0] )

    # 4 ngón còn lại: so sánh tip.y và pip.y (y tăng xuống dưới)
    for t, p in zip(tips[1:], pips[1:]):
        tip = hand_landmarks[t]
        pip = hand_landmarks[p]
        fingers.append( tip[1] < pip[1] )  # nếu tip cao hơn pip (màn hình): ngón giơ

    return fingers

# Nhận diện thumbs-up (simple): ngón cái lên, các ngón khác xuốg
def is_thumbs_up(finger_states, hand_landmarks):
    # finger_states: [thumb, index, middle, ring, pinky]
    # đơn giản: thumb True, others False
    if finger_states[0] and not any(finger_states[1:]):
        # optional: check orientation: thumb tip above wrist (y nhỏ hơn)
        wrist = hand_landmarks[0]
        thumb_tip = hand_landmarks[4]
        return thumb_tip[1] < wrist[1]
    return False

def main():
    cap = cv2.VideoCapture(0)
    # Nếu camera mirror muốn flip = True
    flip = True

    # smoothing for finger count history
    history = deque(maxlen=10)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không thể mở camera")
                break

            if flip:
                frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            labels = []  # list of detected labels e.g. "Left", "Right"
            if results.multi_hand_landmarks:
                for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks,
                                                           results.multi_handedness):
                    # handedness.label có thể là 'Left' hoặc 'Right'
                    label = hand_handedness.classification[0].label
                    labels.append(label)

                    # Chuyển landmark sang tọa độ pixel hoặc normalized (x,y)
                    lm = []
                    for lm_i in hand_landmarks.landmark:
                        lm.append((lm_i.x, lm_i.y))

                    finger_states = fingers_up(lm, handedness=label)
                    count_up = sum(finger_states)
                    history.append(count_up)

                    # Kiểm tra thumbs-up
                    thumbs = is_thumbs_up(finger_states, lm)

                    # Vẽ landmarks và connections
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(255,0,0), thickness=2))

                    # Hiển thị nhãn (hand label và số ngón)
                    # Lấy x,y để gắn text: dùng wrist position (landmark 0)
                    wrist = hand_landmarks.landmark[0]
                    wx, wy = int(wrist.x * w), int(wrist.y * h)
                    text = f"{label} | fingers: {count_up}"
                    if thumbs:
                        text += " | Thumbs Up 👍"
                    cv2.putText(frame, text, (wx-20, wy-20), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0,255,255), 2)

            else:
                # nếu không detect: vẫn có thể trống history
                if len(history) < history.maxlen:
                    history.append(0)

            # Hiển thị số ngón trung bình trong history (giúp ổn định)
            avg_count = int(round(sum(history)/len(history))) if history else 0
            cv2.rectangle(frame, (10,10), (190,60), (0,0,0), -1)
            cv2.putText(frame, f"Avg fingers: {avg_count}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            cv2.imshow("Hand Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC để thoát
                break
            elif key == ord('s'):  # ấn 's' để lưu ảnh
                cv2.imwrite("hand_snapshot.jpg", frame)
                print("Saved hand_snapshot.jpg")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
