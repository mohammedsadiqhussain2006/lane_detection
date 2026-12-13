import html
import os
import shutil
import subprocess
import tempfile
import time

import cv2
import streamlit as st

from src.lane_detection import (
    average_lane_lines,
    detect_lines,
    draw_lanes,
    preprocess,
    process_frame,
    region_of_interest,
)

SAMPLE_VIDEO_PATH = os.path.join("videos", "project_video.mp4")

st.set_page_config(
    page_title="LaneVision · Road Lane Analytics",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    """Apply a refined dark editorial/ADAS styling layer over Streamlit."""
    st.markdown(
        """
<style>
:root {
    --lv-bg: #0A0E17;
    --lv-surface: rgba(17, 24, 39, 0.72);
    --lv-surface-strong: rgba(15, 23, 42, 0.92);
    --lv-border: rgba(148, 163, 184, 0.14);
    --lv-border-accent: rgba(16, 185, 129, 0.35);
    --lv-accent: #10B981;
    --lv-accent-soft: rgba(16, 185, 129, 0.12);
    --lv-text: #F1F5F9;
    --lv-muted: #94A3B8;
    --lv-dim: #64748B;
}

.stApp {
    background:
        radial-gradient(900px 420px at 12% -5%, rgba(16, 185, 129, 0.11), transparent 60%),
        radial-gradient(760px 380px at 92% 0%, rgba(56, 189, 248, 0.08), transparent 55%),
        var(--lv-bg);
    color: var(--lv-text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3.5rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

footer {
    visibility: hidden;
}

.lv-hero {
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.88), rgba(15, 23, 42, 0.68));
    border: 1px solid var(--lv-border);
    border-radius: 18px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    backdrop-filter: blur(12px);
}

.lv-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #34D399;
    background: var(--lv-accent-soft);
    border: 1px solid var(--lv-border-accent);
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.9rem;
}

.lv-dot {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: #34D399;
    box-shadow: 0 0 8px #34D399;
}

.lv-title {
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.1;
    margin: 0 0 0.55rem 0;
    color: #F8FAFC;
}

.lv-title-accent {
    background: linear-gradient(90deg, #34D399 0%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.lv-subtitle {
    color: var(--lv-muted);
    font-size: 0.98rem;
    line-height: 1.55;
    max-width: 720px;
    margin: 0 0 1.25rem 0;
}

.lv-pipeline {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}

.lv-step {
    font-size: 0.76rem;
    color: #CBD5E1;
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 8px;
    padding: 0.32rem 0.68rem;
    letter-spacing: 0.01em;
}

.lv-step span {
    color: #34D399;
    font-weight: 600;
    margin-right: 0.35rem;
    font-variant-numeric: tabular-nums;
}

.lv-section-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--lv-dim);
    margin: 0.25rem 0 0.55rem 0;
}

.lv-card {
    background: var(--lv-surface);
    border: 1px solid var(--lv-border);
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    height: 100%;
}

.lv-card-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-bottom: 0.3rem;
}

.lv-card-body {
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--lv-muted);
    margin: 0;
}

.lv-meta-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.75rem;
    background: var(--lv-surface);
    border: 1px solid var(--lv-border);
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin: 0.75rem 0 1.1rem 0;
}

@media (max-width: 768px) {
    .lv-meta-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.lv-meta-item {
    min-width: 0;
}

.lv-meta-key {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--lv-dim);
    margin-bottom: 0.2rem;
}

.lv-meta-val {
    font-size: 0.92rem;
    font-weight: 600;
    color: #F1F5F9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-variant-numeric: tabular-nums;
}

.lv-panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}

.lv-panel-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: #E2E8F0;
    letter-spacing: 0.01em;
}

.lv-badge {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--lv-border);
    color: var(--lv-muted);
    background: rgba(30, 41, 59, 0.55);
}

.lv-badge-success {
    color: #34D399;
    border-color: var(--lv-border-accent);
    background: var(--lv-accent-soft);
}

.lv-status-line {
    font-size: 0.83rem;
    color: var(--lv-muted);
    font-variant-numeric: tabular-nums;
    margin-top: 0.2rem;
}

.lv-footer-note {
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--lv-border);
    font-size: 0.78rem;
    color: var(--lv-dim);
    text-align: center;
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--lv-surface);
    border: 1px dashed rgba(148, 163, 184, 0.28);
    border-radius: 14px;
    padding: 1rem;
    transition: border-color 0.2s ease, background 0.2s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(16, 185, 129, 0.55);
    background: rgba(17, 24, 39, 0.9);
}

[data-testid="stMetric"] {
    background: var(--lv-surface);
    border: 1px solid var(--lv-border);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
}

[data-testid="stMetricLabel"] {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--lv-dim);
}

[data-testid="stMetricValue"] {
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
    font-variant-numeric: tabular-nums;
}

div[data-testid="stVideo"] video {
    border-radius: 12px;
    border: 1px solid var(--lv-border);
    background: #020617;
}

div[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid var(--lv-border);
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    letter-spacing: 0.01em;
    padding: 0.6rem 1.1rem;
    transition: transform 0.12s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #10B981 0%, #059669 100%);
    border: 1px solid rgba(52, 211, 153, 0.45);
    color: #03150E;
    box-shadow: 0 8px 24px rgba(16, 185, 129, 0.22);
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(16, 185, 129, 0.32);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--lv-border);
    margin-bottom: 1rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 0.55rem 0.95rem;
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--lv-muted);
}

.stTabs [aria-selected="true"] {
    color: #34D399 !important;
}
</style>
""",
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Render the top editorial header and pipeline step bar."""
    st.markdown(
        """
<div class="lv-hero">
<div class="lv-eyebrow"><span class="lv-dot"></span>Classical Computer Vision · Road Analytics</div>
<h1 class="lv-title">Lane<span class="lv-title-accent">Vision</span></h1>
<p class="lv-subtitle">
Precision frame-by-frame lane boundary detection for forward-facing dashcam footage,
combining edge filtering, trapezoidal ROI isolation, and Probabilistic Hough Transform averaging.
</p>
<div class="lv-pipeline">
<div class="lv-step"><span>01</span>Grayscale</div>
<div class="lv-step"><span>02</span>Gaussian Blur</div>
<div class="lv-step"><span>03</span>Canny Edges</div>
<div class="lv-step"><span>04</span>Trapezoidal ROI</div>
<div class="lv-step"><span>05</span>Hough Line Fit</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def format_duration(seconds: float) -> str:
    """Format seconds into m:ss or ss.s."""
    if seconds <= 0:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f} s"
    mins, secs = divmod(int(round(seconds)), 60)
    return f"{mins}:{secs:02d}"


def inspect_video(video_bytes: bytes) -> dict | None:
    """Read video stream metadata without modifying frames."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "probe_video")
        with open(path, "wb") as f:
            f.write(video_bytes)

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        if width <= 0 or height <= 0:
            return None

        duration = (total_frames / fps) if total_frames > 0 and fps > 0 else 0.0
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration": duration,
            "size_mb": len(video_bytes) / (1024 * 1024),
        }


def extract_stage_images(video_bytes: bytes, frame_index: int) -> dict | None:
    """Extract intermediate DIP pipeline stages for a single frame."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "stage_probe")
        with open(path, "wb") as f:
            f.write(video_bytes)

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None

        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return None

        edges = preprocess(frame)
        roi = region_of_interest(edges)
        lines = detect_lines(roi)
        lane_lines = average_lane_lines(frame, lines)
        final_bgr = draw_lanes(frame, lane_lines)

        return {
            "original": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            "edges": edges,
            "roi": roi,
            "final": cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB),
            "segment_count": 0 if lines is None else len(lines),
            "lane_count": len(lane_lines),
        }


def transcode_to_h264(raw_path: str, target_path: str) -> str:
    """Transcode OpenCV mp4v output to browser-friendly H.264 if ffmpeg is present."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return raw_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        raw_path,
        "-c:v",
        "libopenh264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        target_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
        if result.returncode == 0 and os.path.exists(target_path) and os.path.getsize(target_path) > 0:
            return target_path
    except (subprocess.SubprocessError, OSError):
        pass

    return raw_path


def run_lane_detection(video_bytes: bytes, show_live_preview: bool) -> dict | None:
    """Process the full uploaded video and return output bytes plus telemetry."""
    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = os.path.join(temp_dir, "input_video")
        raw_output_path = os.path.join(temp_dir, "raw_output.mp4")
        web_output_path = os.path.join(temp_dir, "lanevision_output.mp4")

        with open(input_path, "wb") as input_file:
            input_file.write(video_bytes)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("OpenCV could not open this video. Please try another MP4, AVI, MOV, or MKV file.")
            return None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if width <= 0 or height <= 0:
            cap.release()
            st.error("Could not read valid dimensions from this video.")
            return None

        writer = cv2.VideoWriter(
            raw_output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            st.error("Could not initialize the MP4 video encoder.")
            return None

        progress_bar = st.progress(0.0)
        status_placeholder = st.empty()
        preview_placeholder = st.empty() if show_live_preview else None

        frame_count = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            processed = process_frame(frame)
            writer.write(processed)
            frame_count += 1

            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0.0

            if total_frames > 0:
                ratio = min(frame_count / total_frames, 1.0)
                progress_bar.progress(ratio)
                pct = ratio * 100.0
                status_text = (
                    f"Processing frame {frame_count:,} of {total_frames:,} "
                    f"({pct:.0f}%) · {current_fps:.1f} fps"
                )
            else:
                status_text = f"Processing frame {frame_count:,} · {current_fps:.1f} fps"

            status_placeholder.markdown(
                f'<div class="lv-status-line">{html.escape(status_text)}</div>',
                unsafe_allow_html=True,
            )

            if preview_placeholder is not None and (frame_count == 1 or frame_count % 24 == 0):
                preview_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                preview_placeholder.image(
                    preview_rgb,
                    caption=f"Live detection preview · Frame {frame_count:,}",
                    width="stretch",
                )

        cap.release()
        writer.release()
        processing_elapsed = time.time() - start_time

        if frame_count == 0 or not os.path.exists(raw_output_path):
            st.error("No frames were processed. Please try another video.")
            return None

        status_placeholder.markdown(
            '<div class="lv-status-line">Finalizing MP4 stream for playback…</div>',
            unsafe_allow_html=True,
        )
        final_path = transcode_to_h264(raw_output_path, web_output_path)

        with open(final_path, "rb") as output_file:
            output_bytes = output_file.read()

        progress_bar.empty()
        status_placeholder.empty()
        if preview_placeholder is not None:
            preview_placeholder.empty()

        return {
            "output_bytes": output_bytes,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "fps": fps,
            "elapsed": processing_elapsed,
        }


def render_meta_strip(name: str, meta: dict) -> None:
    """Render a compact 5-column telemetry strip for the loaded footage."""
    safe_name = html.escape(name)
    frames_str = f"{meta['total_frames']:,}" if meta["total_frames"] > 0 else "Unknown"
    st.markdown(
        f"""
<div class="lv-meta-strip">
<div class="lv-meta-item">
<div class="lv-meta-key">Source Clip</div>
<div class="lv-meta-val" title="{safe_name}">{safe_name}</div>
</div>
<div class="lv-meta-item">
<div class="lv-meta-key">Resolution</div>
<div class="lv-meta-val">{meta['width']} × {meta['height']}</div>
</div>
<div class="lv-meta-item">
<div class="lv-meta-key">Frame Rate</div>
<div class="lv-meta-val">{meta['fps']:.2f} fps</div>
</div>
<div class="lv-meta-item">
<div class="lv-meta-key">Total Frames</div>
<div class="lv-meta-val">{frames_str}</div>
</div>
<div class="lv-meta-item">
<div class="lv-meta-key">Duration · Size</div>
<div class="lv-meta-val">{format_duration(meta['duration'])} · {meta['size_mb']:.1f} MB</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_stage_inspector(video_bytes: bytes, total_frames: int, video_id: str) -> None:
    """Render an interactive 2x2 view of the classical DIP stages for any frame."""
    max_idx = max(total_frames - 1, 0)
    if max_idx > 0:
        frame_idx = st.slider(
            "Inspect frame index",
            min_value=0,
            max_value=max_idx,
            value=min(15, max_idx),
            key=f"stage_slider_{video_id}",
        )
    else:
        frame_idx = 0

    stages = extract_stage_images(video_bytes, frame_idx)
    if not stages:
        st.warning("Could not decode the selected frame for stage inspection.")
        return

    st.caption(
        f"Frame {frame_idx:,} · {stages['segment_count']} Hough segments detected · "
        f"{stages['lane_count']} averaged lane boundary lines"
    )

    row1_col1, row1_col2 = st.columns(2, gap="medium")
    with row1_col1:
        st.image(stages["original"], caption="01 · Original Frame", width="stretch")
    with row1_col2:
        st.image(stages["edges"], caption="02 · Gaussian Blur + Canny Edges", width="stretch")

    row2_col1, row2_col2 = st.columns(2, gap="medium")
    with row2_col1:
        st.image(stages["roi"], caption="03 · Trapezoidal ROI Mask", width="stretch")
    with row2_col2:
        st.image(stages["final"], caption="04 · Hough Fit & Lane Overlay", width="stretch")


def render_empty_state() -> None:
    """Show clean architectural overview cards before any footage is loaded."""
    st.markdown('<div class="lv-section-label">Detection Architecture</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            """
<div class="lv-card">
<div class="lv-card-title">Edge &amp; Noise Conditioning</div>
<p class="lv-card-body">
Converts each BGR frame to luminance grayscale, suppresses high-frequency road texture
with a 5×5 Gaussian kernel, and isolates high-gradient markings via Canny thresholds.
</p>
</div>
""",
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
<div class="lv-card">
<div class="lv-card-title">Trapezoidal Horizon Mask</div>
<p class="lv-card-body">
Constrains edge candidates to the forward-facing carriageway trapezoid, filtering out
skyline clutter, guardrails, and adjacent scenery before line extraction.
</p>
</div>
""",
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
<div class="lv-card">
<div class="lv-card-title">Weighted Slope Averaging</div>
<p class="lv-card-body">
Groups Probabilistic Hough segments into left and right lane candidates by slope sign
and averages their parameters weighted by segment length for steady overlays.
</p>
</div>
""",
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_styles()
    render_hero()

    if "video_meta_cache" not in st.session_state:
        st.session_state["video_meta_cache"] = {}
    if "video_results" not in st.session_state:
        st.session_state["video_results"] = {}
    if "use_sample_video" not in st.session_state:
        st.session_state["use_sample_video"] = False

    has_sample = os.path.exists(SAMPLE_VIDEO_PATH)

    st.markdown('<div class="lv-section-label">Input Footage</div>', unsafe_allow_html=True)
    if has_sample:
        upload_col, sample_col = st.columns([3.2, 1.3], gap="medium")
    else:
        upload_col = st.container()
        sample_col = None

    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload a forward-facing road video",
            type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed",
        )

    if sample_col is not None:
        with sample_col:
            with st.container(border=True):
                st.markdown("**Sample Dashcam Clip**")
                st.caption("Bundled highway test footage (`project_video.mp4`)")
                if st.session_state["use_sample_video"] and uploaded_file is None:
                    if st.button("Clear sample", width="stretch"):
                        st.session_state["use_sample_video"] = False
                        st.rerun()
                else:
                    if st.button("Load sample video", icon=":material/movie:", width="stretch"):
                        st.session_state["use_sample_video"] = True
                        st.rerun()

    video_bytes: bytes | None = None
    video_name = ""
    video_id = ""

    if uploaded_file is not None:
        video_bytes = uploaded_file.getvalue()
        video_name = uploaded_file.name
        video_id = f"upload:{uploaded_file.name}:{len(video_bytes)}"
    elif has_sample and st.session_state["use_sample_video"]:
        with open(SAMPLE_VIDEO_PATH, "rb") as sample_file:
            video_bytes = sample_file.read()
        video_name = os.path.basename(SAMPLE_VIDEO_PATH)
        video_id = f"sample:{video_name}:{len(video_bytes)}"

    if video_bytes is None:
        render_empty_state()
        st.markdown(
            '<div class="lv-footer-note">Note: Straight-line Hough fitting is designed for gentle highway curves and clear lane markings; sharp turns or heavy glare may reduce detection stability.</div>',
            unsafe_allow_html=True,
        )
        return

    meta_cache = st.session_state["video_meta_cache"]
    if video_id not in meta_cache:
        meta = inspect_video(video_bytes)
        if meta is None:
            st.error("OpenCV could not inspect this video file. Please try another clip.")
            return
        meta_cache[video_id] = meta
    meta = meta_cache[video_id]

    render_meta_strip(video_name, meta)

    result = st.session_state["video_results"].get(video_id)

    action_col, toggle_col, badge_col = st.columns([2.2, 1.5, 1.3], gap="medium", vertical_alignment="center")
    with action_col:
        button_label = "Re-run lane detection" if result is not None else "Detect lanes"
        run_clicked = st.button(
            button_label,
            type="primary",
            icon=":material/route:",
            width="stretch",
        )
    with toggle_col:
        show_live_preview = st.toggle(
            "Live frame preview",
            value=True,
            help="Show periodic processed frames while encoding.",
        )
    with badge_col:
        if result is not None:
            st.markdown(
                '<div style="text-align:right;"><span class="lv-badge lv-badge-success">Detection Ready</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align:right;"><span class="lv-badge">Awaiting Run</span></div>',
                unsafe_allow_html=True,
            )

    if run_clicked:
        with st.container(border=True):
            new_result = run_lane_detection(video_bytes, show_live_preview=show_live_preview)
        if new_result is not None:
            st.session_state["video_results"][video_id] = new_result
            st.rerun()

    if result is None:
        tab_preview, tab_stages = st.tabs(["Source Footage", "Pipeline Stage Inspector"])
        with tab_preview:
            st.video(video_bytes)
        with tab_stages:
            render_stage_inspector(video_bytes, meta["total_frames"], video_id)
    else:
        st.markdown('<div class="lv-section-label">Processing Telemetry</div>', unsafe_allow_html=True)
        elapsed = result["elapsed"]
        frame_count = result["frame_count"]
        throughput = frame_count / elapsed if elapsed > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4, gap="medium")
        c1.metric("Frames Processed", f"{frame_count:,}")
        c2.metric("Output Resolution", f"{result['width']} × {result['height']}")
        c3.metric("Source Frame Rate", f"{result['fps']:.2f} fps")
        c4.metric("Processing Time", f"{elapsed:.2f} s", delta=f"{throughput:.1f} fps throughput")

        tab_compare, tab_output, tab_stages = st.tabs(
            ["Side-by-Side Comparison", "Processed Output", "Pipeline Stage Inspector"]
        )

        with tab_compare:
            left_col, right_col = st.columns(2, gap="medium")
            with left_col:
                st.markdown(
                    '<div class="lv-panel-head"><span class="lv-panel-title">Original Footage</span><span class="lv-badge">Input</span></div>',
                    unsafe_allow_html=True,
                )
                st.video(video_bytes)
            with right_col:
                st.markdown(
                    '<div class="lv-panel-head"><span class="lv-panel-title">Detected Lane Overlay</span><span class="lv-badge lv-badge-success">Processed</span></div>',
                    unsafe_allow_html=True,
                )
                st.video(result["output_bytes"])

        with tab_output:
            st.video(result["output_bytes"])

        with tab_stages:
            render_stage_inspector(video_bytes, meta["total_frames"], video_id)

        base_name = os.path.splitext(video_name)[0] or "lanevision"
        st.download_button(
            "Download processed MP4",
            data=result["output_bytes"],
            file_name=f"{base_name}_lanevision.mp4",
            mime="video/mp4",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )

    st.markdown(
        '<div class="lv-footer-note">LaneVision · Classical Digital Image Processing Pipeline</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
