# Football Player Instance Segmentation and Tracking

This project performs real-time instance segmentation, player tracking, team classification, and tactical analysis on football match videos using a custom-trained YOLOv8-seg model integrated with the Roboflow Sports library.

---

## Project Structure

```
examples/soccer/
├── data/
│   ├── best.pt                      # Custom trained YOLOv8m-seg model
│   ├── football-pitch-detection.pt  # Pitch keypoint detection model
│   └── football-ball-detection.pt   # Ball detection model
├── main.py                          # Main entry point
├── heatmap_tracker.py               # Player position heatmap
├── distance_tracker.py              # Player running distance tracker
├── formation_detector.py            # Team formation detector (4-3-3 etc.)
└── requirements.txt
```

---

## What It Does

- **Instance Segmentation**: Detects and segments players, goalkeepers, referees, and the ball using a custom YOLOv8m-seg model trained on tactical camera footage.
- **Player Tracking**: Tracks each player across frames using ByteTrack, assigning consistent IDs.
- **Team Classification**: Automatically classifies players into two teams based on jersey color using SigLIP embeddings.
- **Pitch Localization**: Detects 32 pitch keypoints to map player positions onto a 2D radar view.
- **Heatmap**: Generates per-team and combined heatmaps saved as PNG files after the video ends.
- **Running Distance**: Calculates each player's total running distance in meters using pitch coordinate transformation.
- **Formation Detection**: Estimates team formations (e.g. 4-3-3, 4-4-2) every 5 seconds using KMeans clustering.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/roboflow/sports.git
cd sports

# Install dependencies
pip install git+https://github.com/roboflow/sports.git
pip install ultralytics supervision scikit-learn tqdm
```

Place model files in `examples/soccer/data/`:
- `best.pt` (custom trained model)
- `football-pitch-detection.pt`
- `football-ball-detection.pt`

---

## Usage

```bash
cd examples/soccer

python main.py \
  --source_video_path data/match.mp4 \
  --target_video_path data/output.mp4 \
  --device cuda \
  --mode RADAR
```

### Available Modes

| Mode | Description |
|------|-------------|
| `PITCH_DETECTION` | Shows pitch keypoints and field lines only |
| `PLAYER_DETECTION` | Segmentation masks with bounding boxes |
| `PLAYER_TRACKING` | Tracking with persistent IDs |
| `TEAM_CLASSIFICATION` | Team color classification |
| `RADAR` | Full pipeline: segmentation + tracking + team classification + radar + heatmap + formation + distance |

### Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--source_video_path` | Yes | - | Input video path |
| `--target_video_path` | Yes | - | Output video path |
| `--device` | No | `cpu` | `cuda` or `cpu` |
| `--mode` | No | `PLAYER_DETECTION` | Analysis mode |

---

## Output Files (RADAR mode)

After processing, the following files are saved in the same directory as the input video:

| File | Description |
|------|-------------|
| `output.mp4` | Annotated video with all overlays |
| `heatmap_team_a.png` | Team A player position heatmap |
| `heatmap_team_b.png` | Team B player position heatmap |
| `heatmap_combined.png` | Both teams combined on one image |
| `distances.txt` | Per-player running distance summary |

Terminal also prints a running distance summary table at the end.

---

## Model Details

The custom segmentation model (`best.pt`) was trained on tactical camera footage.

| Property | Value |
|----------|-------|
| Architecture | YOLOv8m-seg |
| Classes | player, goalkeeper, referee, ball |
| Image Size | 1280 x 1280 |
| Training Images | 851 |
| mAP50 (Box) | 0.906 |
| mAP50 (Mask) | 0.849 |
| Ball mAP50 | 0.714 |

---

## Requirements

- Python 3.8+
- CUDA-capable GPU recommended (minimum 4GB VRAM)
- PyTorch with CUDA support
- ultralytics, supervision, scikit-learn, opencv-python, tqdm

## Example
***The output is here: (Note:this is demo because i was able to train the model with limited data. Also, my computer isn't powerfull enough for more better models.)***
![Demo](output.gif)