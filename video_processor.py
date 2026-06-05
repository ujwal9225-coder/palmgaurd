import cv2
import numpy as np
import os
import time
from detector import HandDetector
from processor import VideoProcessor


def process_video(input_path, output_path, mode="blur"):
    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}")
        return False

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("ERROR: Could not open video file!")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    print("=" * 50)
    print("   PalmGuard - Video Processor")
    print("=" * 50)
    print(f"Input:      {os.path.basename(input_path)}")
    print(f"Output:     {os.path.basename(output_path)}")
    print(f"Mode:       {mode.upper()}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS:        {fps:.1f}")
    print(f"Duration:   {duration:.1f}s ({total_frames} frames)")
    print("=" * 50)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not out.isOpened():
        print("ERROR: Could not create output video!")
        cap.release()
        return False

    detector = HandDetector()
    processor = VideoProcessor()

    frame_count = 0
    start_time = time.time()
    hand_detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Detect hand
        finger_masks = detector.get_finger_masks(frame)
        mask = detector.get_combined_mask(finger_masks)
        if mask is None or mask.shape[:2] != (height, width):
            mask = np.zeros((height, width), dtype=np.uint8)

        if np.any(mask > 0):
            hand_detected_count += 1

        # Apply effect
        if mode == "blur":
            output_frame = processor.apply_blur(frame, mask)
        elif mode == "skin":
            output_frame = processor.apply_fake_skin(frame, mask)
        elif mode == "pixelate":
            output_frame = processor.apply_pixelate(frame, mask)
        else:
            output_frame = frame.copy()

        out.write(output_frame)

        # Progress bar
        if total_frames > 0:
            progress = frame_count / total_frames
            bar_len = 40
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            elapsed = time.time() - start_time
            eta = (elapsed / frame_count) * (total_frames - frame_count) if frame_count > 0 else 0
            print(
                f"\r[{'█' * filled}{'░' * (bar_len - filled)}] "
                f"{progress*100:.1f}% | Frame {frame_count}/{total_frames} | ETA: {eta:.0f}s",
                end="", flush=True
            )

    cap.release()
    out.release()

    elapsed = time.time() - start_time
    detection_rate = (hand_detected_count / frame_count * 100) if frame_count > 0 else 0

    print()
    print("=" * 50)
    print("   ✅ Processing Complete!")
    print("=" * 50)
    print(f"Frames processed:  {frame_count}")
    print(f"Hand detected in:  {detection_rate:.1f}% of frames")
    print(f"Time taken:        {elapsed:.1f}s")
    print(f"Output saved to:   {output_path}")
    print("=" * 50)

    return True


if __name__ == "__main__":
    import sys

    print("PalmGuard Video Processor")
    print("-" * 30)

    if len(sys.argv) >= 2:
        input_file = sys.argv[1]
    else:
        input_file = input("Enter path to video file: ").strip()
        input_file = input_file.strip('"').strip("'")

    if len(sys.argv) >= 3:
        mode = sys.argv[2]
    else:
        print("\nSelect mode:")
        print("1. blur")
        print("2. skin")
        print("3. pixelate")
        choice = input("Enter choice (1/2/3) or mode name: ").strip()
        mode_map = {"1": "blur", "2": "skin", "3": "pixelate"}
        mode = mode_map.get(choice, choice)
        if mode not in ["blur", "skin", "pixelate"]:
            mode = "blur"

    base, ext = os.path.splitext(input_file)
    output_file = f"{base}_protected.mp4"

    success = process_video(input_file, output_file, mode)

    if success:
        print(f"\n✅ Done! Protected video at: {output_file}")
    else:
        print("\n❌ Processing failed.")