import os
import time
import cv2

from src.lane_detection import process_frame


INPUT_VIDEO = "videos/project_video.mp4"
OUTPUT_VIDEO = "output/detected_lanes.mp4"


def main():
    os.makedirs("output", exist_ok=True)

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open {INPUT_VIDEO}. Put a road video at that path first."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise SystemExit("Could not create output video.")

    frame_count = 0
    start = time.time()
    print("Starting lane detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out.write(process_frame(frame))
        frame_count += 1

        if frame_count % 50 == 0:
            if total_frames:
                print(f"Processed {frame_count}/{total_frames} frames")
            else:
                print(f"Processed {frame_count} frames")

    cap.release()
    out.release()

    elapsed = time.time() - start
    print("\nProcessing complete!")
    print(f"Frames processed: {frame_count}")
    print(f"Processing time: {elapsed:.2f} seconds")
    print(f"Output: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
