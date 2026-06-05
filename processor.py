import cv2
import numpy as np

class VideoProcessor:

    def apply_blur(self, frame, mask, strength=51):
        """Gaussian blur over hand region"""
        # strength must be odd number
        if strength % 2 == 0:
            strength += 1
        blurred = cv2.GaussianBlur(frame, (strength, strength), 0)
        soft_mask = cv2.GaussianBlur(mask, (21, 21), 0)
        soft_mask_3ch = soft_mask[:, :, np.newaxis] / 255.0
        result = (frame * (1 - soft_mask_3ch) +
                  blurred * soft_mask_3ch).astype(np.uint8)
        return result

    def apply_fake_skin(self, frame, mask):
        """Generate realistic fake skin texture over hand"""

        hand_pixels = frame[mask > 0]
        if len(hand_pixels) == 0:
            return frame

        # Sample average skin tone from hand
        avg_color = hand_pixels.mean(axis=0).astype(np.uint8)

        h, w = frame.shape[:2]

        # Base skin color layer
        skin_base = np.full_like(frame, avg_color)

        # Add natural skin variation noise
        noise = np.random.normal(0, 6, frame.shape).astype(np.int16)
        skin_texture = np.clip(skin_base + noise, 0, 255).astype(np.uint8)

        # Add subtle pore texture
        pore = np.random.normal(0, 2, (h, w)).astype(np.int16)
        skin_texture = np.clip(
            skin_texture + pore[:, :, np.newaxis], 0, 255
        ).astype(np.uint8)

        # Smooth for natural look
        skin_texture = cv2.GaussianBlur(skin_texture, (7, 7), 0)

        # Soft blend edges
        soft_mask = cv2.GaussianBlur(mask, (31, 31), 0)
        soft_mask_3ch = soft_mask[:, :, np.newaxis] / 255.0

        result = (frame * (1 - soft_mask_3ch) +
                  skin_texture * soft_mask_3ch).astype(np.uint8)
        return result

    def apply_pixelate(self, frame, mask, block_size=12):
        """Pixelation over hand region"""
        h, w = frame.shape[:2]
        temp = cv2.resize(
            frame,
            (w // block_size, h // block_size),
            interpolation=cv2.INTER_LINEAR
        )
        pixelated = cv2.resize(temp, (w, h),
                               interpolation=cv2.INTER_NEAREST)
        soft_mask = cv2.GaussianBlur(mask, (21, 21), 0)
        soft_mask_3ch = soft_mask[:, :, np.newaxis] / 255.0
        result = (frame * (1 - soft_mask_3ch) +
                  pixelated * soft_mask_3ch).astype(np.uint8)
        return result


# ---- TEST ----
if __name__ == "__main__":
    from detector import HandDetector
    import cv2

    detector = HandDetector()
    processor = VideoProcessor()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        exit()

    modes = ["blur", "skin", "pixelate"]
    mode_index = 0
    print("SPACE = switch mode | Q = quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        mask = detector.get_combined_mask(frame)
        mode = modes[mode_index]

        if mode == "blur":
            result = processor.apply_blur(frame, mask)
        elif mode == "skin":
            result = processor.apply_fake_skin(frame, mask)
        else:
            result = processor.apply_pixelate(frame, mask)

        cv2.putText(result, f"Mode: {mode}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 255), 2)
        cv2.imshow("PalmGuard", result)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            mode_index = (mode_index + 1) % len(modes)

    cap.release()
    cv2.destroyAllWindows()