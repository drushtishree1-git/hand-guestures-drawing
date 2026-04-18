import argparse
import os
import time

import cv2
import mediapipe as mp
import numpy as np

WIN_NAME = "Hand Gesture Draw"

# Smoothing for the fingertip (lower = smoother, more lag)
SMOOTH_ALPHA = 0.32


def count_fingers_up(hand_landmarks, handedness_label):
    """
    Whether index/middle/ring/pinky are raised (tip above PIP in image space).
    Thumb ignored.
    """
    lm = hand_landmarks.landmark
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    up = []
    for tip_id, pip_id in zip(finger_tips, finger_pips):
        up.append(lm[tip_id].y < lm[pip_id].y)
    index_up, middle_up, ring_up, pinky_up = up
    _ = handedness_label
    return index_up, middle_up, ring_up, pinky_up


def draw_palette(frame, colors_bgr, selected_idx, palette_height=55, margin=10):
    h, w = frame.shape[:2]
    bar_y1 = margin
    bar_y2 = margin + palette_height
    box_w = max(1, (w - 2 * margin) // len(colors_bgr))

    cv2.rectangle(frame, (margin, bar_y1), (w - margin, bar_y2), (30, 30, 30), -1)
    cv2.rectangle(frame, (margin, bar_y1), (w - margin, bar_y2), (80, 80, 80), 1)

    for i, (_, color) in enumerate(colors_bgr):
        x1 = margin + i * box_w
        x2 = margin + (i + 1) * box_w
        cv2.rectangle(frame, (x1, bar_y1), (x2, bar_y2), color, -1)
        if i == selected_idx:
            cv2.rectangle(frame, (x1, bar_y1), (x2, bar_y2), (255, 255, 255), 2)

    return bar_y1, bar_y2, margin, w - margin


def pick_color_from_palette(x, y, colors_bgr, selected_idx, bar_y1, bar_y2, left_x, right_x):
    if not (bar_y1 <= y <= bar_y2):
        return selected_idx
    w = right_x - left_x
    box_w = max(1, w // len(colors_bgr))
    i = int((x - left_x) // box_w)
    if 0 <= i < len(colors_bgr):
        return i
    return selected_idx


def resize_for_window(image_bgr, win_name):
    """Scale image to the OpenCV window client rect (maximize fills the window)."""
    rect_fn = getattr(cv2, "getWindowImageRect", None)
    if rect_fn is None:
        return image_bgr
    try:
        _x, _y, rw, rh = rect_fn(win_name)
    except cv2.error:
        return image_bgr
    if rw <= 1 or rh <= 1:
        return image_bgr
    ih, iw = image_bgr.shape[:2]
    if rw == iw and rh == ih:
        return image_bgr
    return cv2.resize(image_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)


def draw_stroke_segment(canvas, p0, p1, color, radius):
    """Overlapping circles along the segment to reduce gaps when moving fast."""
    if p0 is None:
        return
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dist = float(np.hypot(dx, dy))
    if dist < 0.5:
        cv2.circle(canvas, (int(p1[0]), int(p1[1])), radius, color, -1, lineType=cv2.LINE_AA)
        return
    step = max(2, max(1, radius // 2))
    n = max(1, int(np.ceil(dist / step)))
    for i in range(n + 1):
        t = i / n
        x = int(round(p0[0] * (1 - t) + p1[0] * t))
        y = int(round(p0[1] * (1 - t) + p1[1] * t))
        cv2.circle(canvas, (x, y), radius, color, -1, lineType=cv2.LINE_AA)


def smooth_point(x, y, prev, alpha):
    if prev is None:
        return float(x), float(y), (float(x), float(y))
    px, py = prev
    sx = alpha * x + (1.0 - alpha) * px
    sy = alpha * y + (1.0 - alpha) * py
    return sx, sy, (sx, sy)


def main():
    parser = argparse.ArgumentParser(description="Hand-gesture drawing (OpenCV + MediaPipe).")
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument("--mirror", action="store_true", help="Mirror webcam (natural drawing).")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false", help="Do not mirror.")
    parser.add_argument(
        "--save-dir",
        type=str,
        default="captures",
        help="Directory to store saved drawings.",
    )
    parser.set_defaults(mirror=True)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try --camera 1.")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    mp_drawing = mp.solutions.drawing_utils

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read from webcam.")

    if args.mirror:
        frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, w, h)

    colors_bgr = [
        ("Red", (0, 0, 255)),
        ("Green", (0, 255, 0)),
        ("Blue", (255, 0, 0)),
        ("Yellow", (0, 255, 255)),
        ("Magenta", (255, 0, 255)),
        ("Cyan", (255, 255, 0)),
        ("White", (255, 255, 255)),
    ]

    selected_idx = 0
    prev_pt = None
    prev_mode = None
    smooth_state = None

    last_clear_time = 0.0
    clear_cooldown_s = 1.2
    fist_clear_frames = 0
    fist_clear_need_frames = 22

    draw_radius = max(3, 8 // 2)
    eraser_radius = max(6, 22 // 2)
    min_draw_radius, max_draw_radius = 2, 28
    min_eraser_radius, max_eraser_radius = 6, 48

    # Canvas history for undo snapshots.
    undo_stack = []
    max_undo = 15

    status_msg = "Ready"
    status_expires_at = 0.0

    def show_status(msg, seconds=1.4):
        nonlocal status_msg, status_expires_at
        status_msg = msg
        status_expires_at = time.time() + seconds

    def push_undo_snapshot():
        if len(undo_stack) >= max_undo:
            undo_stack.pop(0)
        undo_stack.append(canvas.copy())

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        if frame.shape[0] != h or frame.shape[1] != w:
            h, w = frame.shape[:2]
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        bar_y1, bar_y2, left_x, right_x = draw_palette(frame, colors_bgr, selected_idx)

        draw_mode = False
        erase_mode = False

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness_label = "Unknown"
            if results.multi_handedness:
                handedness_label = results.multi_handedness[0].classification[0].label

            index_up, middle_up, ring_up, pinky_up = count_fingers_up(
                hand_landmarks, handedness_label
            )
            any_up = index_up or middle_up or ring_up or pinky_up

            if index_up and not middle_up and not ring_up and not pinky_up:
                draw_mode = True
                fist_clear_frames = 0
            elif index_up and middle_up and not ring_up and not pinky_up:
                erase_mode = True
                fist_clear_frames = 0
            elif not any_up:
                fist_clear_frames += 1
                if fist_clear_frames >= fist_clear_need_frames:
                    now = time.time()
                    if now - last_clear_time > clear_cooldown_s:
                        push_undo_snapshot()
                        canvas[:] = 0
                        prev_pt = None
                        smooth_state = None
                        last_clear_time = now
                        show_status("Canvas cleared")
                    fist_clear_frames = 0
            else:
                fist_clear_frames = 0

            index_tip = hand_landmarks.landmark[8]
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            cv2.circle(frame, (x, y), 9, colors_bgr[selected_idx][1], -1)
            cv2.circle(frame, (x, y), 9, (50, 50, 50), 2)

            selected_idx = pick_color_from_palette(
                x, y, colors_bgr, selected_idx, bar_y1, bar_y2, left_x, right_x
            )

            in_palette = bar_y1 <= y <= bar_y2
            mode = "draw" if draw_mode else "erase" if erase_mode else "idle"

            if mode != prev_mode:
                prev_pt = None
                smooth_state = None
                prev_mode = mode

            if not in_palette and (draw_mode or erase_mode):
                sx, sy, smooth_state = smooth_point(x, y, smooth_state, SMOOTH_ALPHA)
                pt = (int(round(sx)), int(round(sy)))

                color = colors_bgr[selected_idx][1]
                rad = draw_radius
                if erase_mode:
                    color = (0, 0, 0)
                    rad = eraser_radius

                if prev_pt is not None:
                    draw_stroke_segment(canvas, prev_pt, pt, color, rad)
                else:
                    push_undo_snapshot()
                    cv2.circle(canvas, pt, rad, color, -1, lineType=cv2.LINE_AA)
                prev_pt = pt
            elif draw_mode and in_palette:
                prev_pt = None
                smooth_state = None
            elif erase_mode and in_palette:
                prev_pt = None
                smooth_state = None
            else:
                prev_pt = None
                smooth_state = None

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        else:
            prev_pt = None
            prev_mode = None
            smooth_state = None
            fist_clear_frames = 0

        combined = frame.copy()
        stroke_mask = np.any(canvas > 8, axis=2)
        combined[stroke_mask] = canvas[stroke_mask]

        cv2.putText(
            combined,
            (
                "Index: Draw | Index+Middle: Erase | Palette: Color | Hold fist ~1s: Clear | "
                "C:Clear U:Undo S:Save +/-:Size Q:Quit"
            ),
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        active_status = status_msg if time.time() < status_expires_at else ""
        if active_status:
            cv2.putText(
                combined,
                active_status,
                (10, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (80, 255, 140),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            combined,
            f"Brush: {draw_radius*2}px | Eraser: {eraser_radius*2}px",
            (10, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        display = resize_for_window(combined, WIN_NAME)
        cv2.imshow(WIN_NAME, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord("c"):
            push_undo_snapshot()
            canvas[:] = 0
            prev_pt = None
            smooth_state = None
            last_clear_time = time.time()
            show_status("Canvas cleared")
        elif key in (ord("u"), ord("U")):
            if undo_stack:
                canvas = undo_stack.pop()
                prev_pt = None
                smooth_state = None
                show_status("Undo")
            else:
                show_status("Nothing to undo")
        elif key in (ord("s"), ord("S")):
            os.makedirs(args.save_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(args.save_dir, f"drawing_{stamp}.png")
            cv2.imwrite(out_path, combined)
            show_status(f"Saved: {out_path}")
        elif key in (ord("+"), ord("=")):
            draw_radius = min(max_draw_radius, draw_radius + 1)
            eraser_radius = min(max_eraser_radius, eraser_radius + 2)
            show_status("Brush size increased")
        elif key in (ord("-"), ord("_")):
            draw_radius = max(min_draw_radius, draw_radius - 1)
            eraser_radius = max(min_eraser_radius, eraser_radius - 2)
            show_status("Brush size decreased")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
