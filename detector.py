import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand detection model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )
    print("Model downloaded!")

# Finger chains: MCP → PIP → DIP → TIP landmark indices
FINGER_CHAINS = {
    "thumb":  [1, 2, 3, 4],
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "pinky":  [17, 18, 19, 20],
}

# Bone definitions per finger using ORIGINAL widths (start, end, w_start, w_end)
# These match the original code's bone list exactly
FINGER_BONES = {
    "thumb":  [(1, 2, 20, 18), (2, 3, 18, 16), (3, 4, 16, 13)],
    "index":  [(5, 6, 20, 18), (6, 7, 18, 15), (7, 8, 15, 12)],
    "middle": [(9, 10, 21, 19), (10, 11, 19, 16), (11, 12, 16, 13)],
    "ring":   [(13, 14, 20, 18), (14, 15, 18, 15), (15, 16, 15, 12)],
    "pinky":  [(17, 18, 17, 15), (18, 19, 15, 12), (19, 20, 12, 10)],
}

# Joint radii from original code
JOINT_RADII = {
    0: 22,
    1: 18, 2: 17, 3: 15, 4: 13,
    5: 18, 6: 16, 7: 14, 8: 12,
    9: 19, 10: 17, 11: 15, 12: 13,
    13: 18, 14: 16, 15: 14, 16: 12,
    17: 16, 18: 14, 19: 12, 20: 10,
}

# Finger tip caps: (base_joint, tip_joint, radius)
FINGER_TIPS = {
    "thumb":  (3, 4, 13),
    "index":  (7, 8, 12),
    "middle": (11, 12, 13),
    "ring":   (15, 16, 12),
    "pinky":  (19, 20, 10),
}


class HandDetector:
    def __init__(self):
        self._make_detectors()
        self.timestamp = 0
        self.last_finger_masks = None
        self.no_detect_count = 0

    def _make_detectors(self):
        base = python.BaseOptions(model_asset_path=MODEL_PATH)
        self.detector_normal = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base,
                num_hands=4,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=vision.RunningMode.VIDEO,
            )
        )
        base2 = python.BaseOptions(model_asset_path=MODEL_PATH)
        self.detector_closeup = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base2,
                num_hands=4,
                min_hand_detection_confidence=0.3,
                min_tracking_confidence=0.3,
                running_mode=vision.RunningMode.IMAGE,
            )
        )

    # ── Same helpers as original ──────────────────────────────────────────

    def _bone_polygon(self, p1, p2, w1, w2):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = max(np.sqrt(dx*dx + dy*dy), 1)
        ux = -dy / length
        uy =  dx / length
        return np.array([
            [int(p1[0] + ux*w1), int(p1[1] + uy*w1)],
            [int(p1[0] - ux*w1), int(p1[1] - uy*w1)],
            [int(p2[0] - ux*w2), int(p2[1] - uy*w2)],
            [int(p2[0] + ux*w2), int(p2[1] + uy*w2)],
        ], dtype=np.int32)

    def _hand_scale(self, pts):
        wrist   = pts[0].astype(float)
        mid_mcp = pts[9].astype(float)
        hand_size = np.linalg.norm(mid_mcp - wrist)
        return max(hand_size / 100.0, 0.5)

    # ── Per-finger mask using original bone widths ────────────────────────

    def _draw_finger_mask(self, pts, finger_name, mask, ds):
        """Draw ONE finger onto mask using original scaled widths."""
        def s(x): return max(1, int(x * ds))

        for (a, b, wa, wb) in FINGER_BONES[finger_name]:
            poly = self._bone_polygon(pts[a], pts[b], s(wa), s(wb))
            cv2.fillPoly(mask, [poly], 255)

        # Joints along the finger
        for idx in FINGER_CHAINS[finger_name]:
            cv2.circle(mask, tuple(pts[idx]), s(JOINT_RADII[idx]), 255, -1)

        # Fingertip cap
        base_j, tip_j, r = FINGER_TIPS[finger_name]
        cv2.circle(mask, tuple(pts[tip_j]), s(r), 255, -1)

    # ── Palm mask using original palm logic ───────────────────────────────

    def _draw_palm_mask(self, pts, mask, ds):
        """Draw palm region using original triangles, hull, and inter-MCP bones."""
        def s(x): return max(1, int(x * ds))

        # Wrist bone (landmark 0→1)
        poly = self._bone_polygon(pts[0], pts[1], s(22), s(20))
        cv2.fillPoly(mask, [poly], 255)

        # Wrist joint
        cv2.circle(mask, tuple(pts[0]), s(22), 255, -1)

        # Palm convex hull
        palm_indices = [0, 1, 2, 5, 9, 13, 17, 18]
        palm_pts = pts[palm_indices]
        hull = cv2.convexHull(palm_pts)
        cv2.fillConvexPoly(mask, hull, 255)

        # Palm triangles (same as original)
        triangles = [
            [0, 5, 9], [0, 9, 13], [0, 13, 17],
            [0, 1, 5], [5, 9, 13], [9, 13, 17],
        ]
        for tri in triangles:
            cv2.fillPoly(mask, [pts[tri]], 255)

        # Inter-MCP bones
        for s_idx, e_idx in [(5, 9), (9, 13), (13, 17)]:
            poly = self._bone_polygon(pts[s_idx], pts[e_idx], s(14), s(14))
            cv2.fillPoly(mask, [poly], 255)

        # Wrist to pinky MCP and wrist to index MCP
        poly = self._bone_polygon(pts[0], pts[17], s(20), s(18))
        cv2.fillPoly(mask, [poly], 255)
        poly = self._bone_polygon(pts[0], pts[5], s(20), s(18))
        cv2.fillPoly(mask, [poly], 255)

        # MCP joints on palm edge
        for idx in [0, 1, 2, 5, 9, 13, 17]:
            cv2.circle(mask, tuple(pts[idx]), s(JOINT_RADII[idx]), 255, -1)

    # ── Build all masks from one hand's landmarks ─────────────────────────

    def _build_masks(self, pts, shape):
        """
        Returns dict with keys: 'thumb','index','middle','ring','pinky','palm'
        Each value is a uint8 mask of same size as frame.
        """
        h, w = shape[:2]
        pts = pts.copy()
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

        ds = self._hand_scale(pts)

        masks = {}

        # Palm
        m = np.zeros((h, w), dtype=np.uint8)
        self._draw_palm_mask(pts, m, ds)
        m = cv2.GaussianBlur(m, (5, 5), 0)
        _, m = cv2.threshold(m, 150, 255, cv2.THRESH_BINARY)
        masks["palm"] = m

        # Each finger
        for fname in FINGER_CHAINS:
            m = np.zeros((h, w), dtype=np.uint8)
            self._draw_finger_mask(pts, fname, m, ds)
            m = cv2.GaussianBlur(m, (5, 5), 0)
            _, m = cv2.threshold(m, 150, 255, cv2.THRESH_BINARY)
            masks[fname] = m

        return masks

    def _merge_multi_hand(self, all_masks_list, shape):
        """Merge masks from multiple hands (OR together per region)."""
        h, w = shape[:2]
        keys = ["palm", "thumb", "index", "middle", "ring", "pinky"]
        merged = {k: np.zeros((h, w), dtype=np.uint8) for k in keys}
        for hand_masks in all_masks_list:
            for k in keys:
                merged[k] = cv2.bitwise_or(merged[k], hand_masks[k])
        return merged

    # ── Close-up fallback (same scaling logic as original) ────────────────

    def _try_closeup(self, frame):
        h, w = frame.shape[:2]
        for scale in [0.5, 0.4, 0.3]:
            small = cv2.resize(frame, (int(w * scale), int(h * scale)))
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.detector_closeup.detect(mp_image)

            if result.hand_landmarks:
                all_masks_list = []
                for hand in result.hand_landmarks:
                    pts = np.array(
                        [[int(lm.x * w), int(lm.y * h)] for lm in hand],
                        dtype=np.int32
                    )
                    all_masks_list.append(self._build_masks(pts, frame.shape))
                return self._merge_multi_hand(all_masks_list, frame.shape)
        return None

    # ── Public API ────────────────────────────────────────────────────────

    def get_finger_masks(self, frame):
        """
        Returns dict:
          { 'palm': mask, 'thumb': mask, 'index': mask,
            'middle': mask, 'ring': mask, 'pinky': mask }
        Each mask is uint8, 255 = region to blur.
        """
        h, w = frame.shape[:2]
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self.timestamp += 1
        result = self.detector_normal.detect_for_video(mp_image, self.timestamp)

        keys  = ["palm", "thumb", "index", "middle", "ring", "pinky"]
        empty = {k: np.zeros((h, w), dtype=np.uint8) for k in keys}

        if result.hand_landmarks:
            self.no_detect_count = 0
            all_masks_list = []
            for hand in result.hand_landmarks:
                pts = np.array(
                    [[int(lm.x * w), int(lm.y * h)] for lm in hand],
                    dtype=np.int32
                )
                all_masks_list.append(self._build_masks(pts, frame.shape))
            merged = self._merge_multi_hand(all_masks_list, frame.shape)
            self.last_finger_masks = merged
            return merged

        else:
            self.no_detect_count += 1
            closeup = self._try_closeup(frame)
            if closeup is not None:
                self.last_finger_masks = closeup
                return closeup
            elif self.last_finger_masks is not None and self.no_detect_count < 5:
                return self.last_finger_masks
            else:
                self.last_finger_masks = None
                return empty

    def apply_finger_blur(self, frame, finger_masks, blur_strength=51):
        """
        Blur only the masked finger/palm regions. Background untouched.
        blur_strength must be odd.
        """
        blur_strength = blur_strength | 1   # ensure odd
        result        = frame.copy()
        blurred       = cv2.GaussianBlur(frame, (blur_strength, blur_strength), 0)

        for mask in finger_masks.values():
            if not np.any(mask > 0):
                continue
            mask3  = cv2.merge([mask, mask, mask])
            result = np.where(mask3 == 255, blurred, result)

        return result.astype(np.uint8)

    def get_combined_mask(self, finger_masks):
        if finger_masks is None:
           return np.zeros((480, 640), dtype=np.uint8)
        if isinstance(finger_masks, np.ndarray):
           return finger_masks
        combined = None
        for m in finger_masks.values():
           if m is not None:
                combined = m if combined is None else cv2.bitwise_or(combined, m)
        if combined is None:
         return np.zeros((480, 640), dtype=np.uint8)
        return combined

# ── Color map for debug overlay ───────────────────────────────────────────

REGION_COLORS_BGR = {
    "palm":   (180, 180, 180),
    "thumb":  ( 80,  80, 255),
    "index":  ( 80, 200,  80),
    "middle": (255,  80,  80),
    "ring":   ( 50, 200, 255),
    "pinky":  (255,  80, 220),
}

def draw_region_overlay(frame, finger_masks, alpha=0.4):
    overlay = frame.copy()
    for fname, mask in finger_masks.items():
        if not np.any(mask > 0):
            continue
        color   = REGION_COLORS_BGR[fname]
        colored = np.full_like(frame, color)
        mask3   = cv2.merge([mask, mask, mask])
        overlay = np.where(mask3 == 255,
                           cv2.addWeighted(overlay, 1 - alpha, colored, alpha, 0),
                           overlay)
    return overlay


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    detector = HandDetector()
    cap      = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        exit()

    print("Controls:  V = toggle view mode    Q = quit")

    VIEW_MODES = ["blur", "overlay", "combined"]
    view_idx   = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        finger_masks  = detector.get_finger_masks(frame)
        combined_mask = detector.get_combined_mask(finger_masks)
        any_detected  = np.any(combined_mask > 0)
        mode          = VIEW_MODES[view_idx]

        if mode == "blur":
            display = detector.apply_finger_blur(frame, finger_masks, blur_strength=55)
        elif mode == "overlay":
            display = draw_region_overlay(frame, finger_masks)
        else:
            display = detector.apply_finger_blur(frame, finger_masks, blur_strength=55)
            display = draw_region_overlay(display, finger_masks, alpha=0.15)

        # HUD
        status = "Hand Detected" if any_detected else "No Hand"
        color  = (0, 255, 0) if any_detected else (0, 0, 255)
        cv2.putText(display, status,            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(display, f"Mode: {mode}",   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

        x = 10
        for fname in ["palm", "thumb", "index", "middle", "ring", "pinky"]:
            active  = np.any(finger_masks[fname] > 0)
            fc      = REGION_COLORS_BGR[fname] if active else (60, 60, 60)
            cv2.putText(display, fname[:3].upper(), (x, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, fc, 1)
            x += 52

        cv2.imshow("PalmGuard - Per-Finger + Palm Blur", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('v'):
            view_idx = (view_idx + 1) % len(VIEW_MODES)
            print(f"View: {VIEW_MODES[view_idx]}")

    cap.release()
    cv2.destroyAllWindows()
    print("Done!")