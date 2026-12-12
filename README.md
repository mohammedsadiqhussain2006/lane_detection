# LaneVision

Video-based lane detection using classical digital image processing.

## Features

- Upload a road video in the Streamlit interface.
- Process the video frame by frame.
- Detect lane boundaries using Canny edges and Probabilistic Hough Transform.
- Preview and download the processed MP4.
- Display basic processing statistics.

## Setup (Fedora / Linux)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Optional command-line test

Place a road video at `videos/project_video.mp4`, then run:

```bash
python test_video.py
```

The processed video is saved as `output/detected_lanes.mp4`.

## Pipeline

1. BGR to grayscale conversion
2. Gaussian blur
3. Canny edge detection
4. Trapezoidal region-of-interest mask
5. Probabilistic Hough line transform
6. Slope-based left/right grouping and weighted averaging
7. Draw lane boundaries on the original frame

## Limitations

This is an educational classical-computer-vision prototype. The simple straight-line model may perform poorly on curved roads, poor lighting, worn or missing lane markings, occlusions, and unusual camera angles. It is not intended for autonomous-driving or safety-critical use.
