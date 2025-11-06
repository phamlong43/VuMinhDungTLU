import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
from multiprocessing import Process, Queue, Event
import time
import os

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
QUEUE_MAX_SIZE = 5
CONFIDENCE_THRESHOLD = 0.7
INFERENCE_SKIP = 2
VERBOSE = False

def capture_frame(queue, stop_event):
    # Prefer DirectShow on Windows to reduce camera startup latency; fallback to default if needed
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Capture: Lỗi - Không mở được camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # Reduce internal buffering if backend supports it (lower latency)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    print("Capture: Đang chạy...")
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            print("Capture: Không đọc được frame.")
            break

        # Drop oldest if queue is full to avoid blocking
        if queue.full():
            try:
                queue.get_nowait()
            except Exception:
                pass
        try:
            queue.put_nowait(frame)
        except Exception:
            # If still can't enqueue, skip this frame
            pass

    cap.release()
    print("Capture: Đã thoát.")


def hand_inference(input_queue, output_queue, stop_event):
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    try:
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, "MLP_Hand.tflite")
        le_path = os.path.join(base_dir, "label_encoder.pkl")

        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Warm up TFLite to reduce first-inference latency
        try:
            warm = np.zeros((1, input_details[0]['shape'][1]), dtype=np.float32)
            interpreter.set_tensor(input_details[0]['index'], warm)
            interpreter.invoke()
        except Exception:
            pass

        le = joblib.load(le_path)
        if VERBOSE:
            print(f"Đã load model thành công. Các nhãn: {list(le.classes_)}")
    except Exception as e:
        print(f"Lỗi load model: {e}")
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    # Warm up mediapipe graph
    try:
        _ = hands.process(np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8))
    except Exception:
        pass

    print("Inference: Đang chạy...")

    frame_count = 0
    last_confidence = 0.0
    last_label = None

    while not stop_event.is_set():
        try:
            frame = input_queue.get(timeout=0.2)
        except Exception:
            continue
        if frame is None:
            break

        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_rgb.flags.writeable = False
        # Frame skipping to reduce CPU load
        do_infer = (frame_count % INFERENCE_SKIP == 0)
        results = hands.process(img_rgb) if do_infer else None
        img_rgb.flags.writeable = True

        annotated_frame = frame.copy()

        if results and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                landmark_list = []
                for lm in hand_landmarks.landmark:
                    landmark_list.extend([lm.x, lm.y, lm.z])

                if len(landmark_list) == 63:
                    input_data = np.array(landmark_list, dtype=np.float32).reshape(1, -1)
                    interpreter.set_tensor(input_details[0]['index'], input_data)
                    interpreter.invoke()
                    prediction = interpreter.get_tensor(output_details[0]['index'])

                    label_index = np.argmax(prediction)
                    confidence = prediction[0][label_index]

                    if confidence > CONFIDENCE_THRESHOLD:
                        gesture_label = le.inverse_transform([label_index])[0]
                        last_label = gesture_label
                        last_confidence = float(confidence)
                        if VERBOSE:
                            print(f"[Dự đoán] {gesture_label} ({confidence*100:.1f}%)")

                        color = (0, 255, 0) if confidence > 0.8 else (0, 165, 255)

                        cv2.putText(
                            annotated_frame,
                            f"Ky hieu: {gesture_label}",
                            (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            color,
                            3
                        )
                        
                        cv2.putText(
                            annotated_frame,
                            f"Do tin cay: {confidence*100:.1f}%",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2
                        )
                    # If confidence is low, fall back to last known good label (no extra print)
                # If landmark count mismatch, skip silently
        # If we skipped inference this frame, draw last known prediction (if any)
        if not (results and results.multi_hand_landmarks) and last_label is not None and last_confidence > CONFIDENCE_THRESHOLD:
            color = (0, 255, 0) if last_confidence > 0.8 else (0, 165, 255)
            cv2.putText(
                annotated_frame,
                f"Ky hieu: {last_label}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color,
                3
            )
            cv2.putText(
                annotated_frame,
                f"Do tin cay: {last_confidence*100:.1f}%",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        frame_count += 1

        if output_queue.full():
            try:
                output_queue.get_nowait()
            except Exception:
                pass
        try:
            output_queue.put_nowait(annotated_frame)
        except Exception:
            pass


def display_frame(queue, stop_event):
    print("Display: Đang chạy...")
    window_name = "Hand Gesture (TFLite)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    while not stop_event.is_set():
        try:
            frame = queue.get(timeout=0.2)
        except Exception:
            # Poll for keypress even when queue is temporarily empty
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break
            continue

        if frame is None:
            break

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break

    cv2.destroyAllWindows()
    print("Display: Đã thoát.")


if __name__ == '__main__':
    print("Main: Khởi tạo các tiến trình...")
    stop_event = Event()
    input_q = Queue(maxsize=QUEUE_MAX_SIZE)
    output_q = Queue(maxsize=QUEUE_MAX_SIZE)

    p_capture = Process(target=capture_frame, args=(input_q, stop_event), daemon=True)
    p_infer = Process(target=hand_inference, args=(input_q, output_q, stop_event), daemon=True)
    p_display = Process(target=display_frame, args=(output_q, stop_event), daemon=True)

    p_capture.start()
    p_infer.start()
    p_display.start()

    print("Main: Đang chạy. Nhấn 'q' để thoát.")

    try:
        # Wait for display process to exit (user pressed 'q')
        p_display.join()
    except KeyboardInterrupt:
        stop_event.set()

    # Signal all processes to stop
    stop_event.set()

    # Unblock queues so consumers/producers can finish
    try:
        input_q.put_nowait(None)
    except Exception:
        pass
    try:
        output_q.put_nowait(None)
    except Exception:
        pass

    # Graceful joins with timeouts, then force terminate if needed
    for p in (p_infer, p_capture):
        p.join(timeout=2.0)
        if p.is_alive():
            p.terminate()
            p.join()

    print("Main: Tất cả tiến trình đã thoát.")
