import os
import tempfile
import time

import cv2
import streamlit as st

from src.lane_detection import process_frame


st.set_page_config(
    page_title="LaneVision",
    page_icon="🛣️",
    layout="wide"
)

st.title("🛣️ LaneVision")
st.subheader("Video-Based Lane Detection using Digital Image Processing")
st.write(
    "Upload a forward-facing road video. LaneVision processes it frame by "
    "frame using grayscale conversion, Gaussian blur, Canny edge detection, "
    "ROI masking, and the Probabilistic Hough Transform."
)

st.info(
    "Best results come from forward-facing road footage with visible lane "
    "markings. This is an educational prototype, not a driving-safety system."
)

uploaded_file = st.file_uploader(
    "Choose a road video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:
    video_bytes = uploaded_file.getvalue()

    st.markdown("### Original video")
    st.video(video_bytes)

    if st.button("🚗 Detect lanes", type="primary", use_container_width=True):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input_video")
            output_path = os.path.join(temp_dir, "lanevision_output.mp4")

            with open(input_path, "wb") as input_file:
                input_file.write(video_bytes)

            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                st.error("OpenCV could not open this video. Try another MP4 file.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 25.0

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if width <= 0 or height <= 0:
                cap.release()
                st.error("Could not read the video's dimensions.")
                st.stop()

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():
                cap.release()
                st.error("Could not create the processed MP4.")
                st.stop()

            progress = st.progress(0)
            status = st.empty()
            frame_count = 0
            start_time = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                processed = process_frame(frame)
                writer.write(processed)
                frame_count += 1

                if total_frames > 0:
                    progress.progress(min(frame_count / total_frames, 1.0))

                status.write(
                    f"Processing frame {frame_count}"
                    + (f" of {total_frames}" if total_frames > 0 else "")
                )

            cap.release()
            writer.release()

            elapsed = time.time() - start_time

            if frame_count == 0 or not os.path.exists(output_path):
                st.error("No frames were processed. Please try another video.")
                st.stop()

            with open(output_path, "rb") as output_file:
                output_bytes = output_file.read()

            st.success("Lane detection completed!")

            st.markdown("### Processed video")
            st.video(output_bytes)

            st.markdown("### Processing statistics")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Frames processed", f"{frame_count:,}")
            col2.metric("Resolution", f"{width} × {height}")
            col3.metric("Source FPS", f"{fps:.2f}")
            col4.metric("Processing time", f"{elapsed:.2f} s")

            processing_fps = frame_count / elapsed if elapsed > 0 else 0
            st.caption(f"Processing speed: {processing_fps:.2f} frames/second")

            st.download_button(
                "⬇️ Download processed video",
                data=output_bytes,
                file_name="lanevision_output.mp4",
                mime="video/mp4",
                use_container_width=True
            )
