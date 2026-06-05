import cv2
import numpy as np
from detector import HandDetector
from processor import VideoProcessor

def main():
    detector = HandDetector()
    processor = VideoProcessor()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        exit()

    # Modes to cycle through
    modes = ["blur", "skin", "pixelate"]
    mode_index = 0

    print("=" * 40)
    print("   PalmGuard - Live Protection")
    print("=" * 40)
    print("SPACE = switch mode")
    print("Q     = quit")
    print(f"Current mode: {modes[mode_index]}")
    print("=" * 40)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # ── Step 1: Detect hand and get mask ──
        finger_masks = detector.get_finger_masks(frame)
        mask = detector.get_combined_mask(finger_masks)
        if mask is None:
            mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)

        # ── Step 2: Apply selected effect ──
        mode = modes[mode_index]
        if mode == "blur":
            output = processor.apply_blur(frame, mask)
        elif mode == "skin":
            output = processor.apply_fake_skin(frame, mask)
        elif mode == "pixelate":
            output = processor.apply_pixelate(frame, mask)
        else:
            output = frame.copy()

        # ── Step 3: Show mask outline for reference ──
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(output, contours, -1, (0, 255, 255), 1)

        # ── Step 4: Display info on screen ──
        cv2.putText(output, f"Mode: {mode.upper()}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 2)
        cv2.putText(output, "SPACE=switch  Q=quit",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1)

        # ── Step 5: Show detection status ──
        if np.any(mask > 0):
            status = "Hand Detected"
            color = (0, 255, 0)
        else:
            status = "No Hand"
            color = (0, 0, 255)

        cv2.putText(output, status,
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

        cv2.imshow("PalmGuard", output)

        # ── Key controls ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            mode_index = (mode_index + 1) % len(modes)
            print(f"Switched to: {modes[mode_index]}")

    cap.release()
    cv2.destroyAllWindows()
    print("PalmGuard stopped.")


if __name__ == "__main__":
    main()