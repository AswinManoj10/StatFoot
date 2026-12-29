# ⚽ StatFoot – AI-Powered Football Analytics & Player Tracking

**StatFoot** is a computer vision and deep learning project designed to analyze football match videos and extract meaningful player and team analytics.

The system uses YOLO-based detection, player tracking, team classification, pitch mapping and spatial analysis to transform match footage into structured football performance insights.

## 🚀 Key Features

- **Player Detection:** Detects football players using YOLO-based models.
- **Ball Detection:** Identifies and tracks the football.
- **Player Tracking:** Maintains player identities across video frames using tracking algorithms.
- **Team Classification:** Groups players based on visual and jersey-color features.
- **Pitch Detection:** Detects pitch keypoints and maps player positions onto a football field.
- **Formation Analysis:** Analyzes team positioning and formation patterns.
- **Player Statistics:** Generates player movement and performance statistics.
- **Heatmap Generation:** Visualizes player activity and movement distribution.
- **Web Interface:** Provides a web-based interface for submitting and analyzing match videos.

## 🧠 Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Computer Vision | OpenCV |
| Object Detection | YOLO / Ultralytics |
| Player Tracking | ByteTrack / tracking pipeline |
| Machine Learning | PyTorch, Scikit-learn |
| Data Processing | NumPy, Pandas, SciPy |
| Visualization | Matplotlib |
| Backend | FastAPI, Uvicorn |
| Testing | Pytest |

## 🏗️ Project Architecture

```text
StatFoot/
│
├── data/                  # Model weights
│
├── src/
│   └── sportsvision/      # Core analytics modules
│       ├── analytics.py
│       ├── autocal.py
│       ├── ball.py
│       ├── cli.py
│       ├── detector.py
│       ├── formation.py
│       ├── geometry.py
│       ├── pipeline.py
│       ├── pitch.py
│       ├── team.py
│       └── visualize.py
│
├── scripts/               # Setup and evaluation scripts
├── train/                 # Model training scripts
├── tests/                 # Test cases
├── web/                   # Web interface
│
├── jobs/                  # Generated analysis files (not committed)
│
├── main.py
├── run.py
├── server.py
├── requirements.txt
├── setup.bat
├── start.bat
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/AswinManoj10/StatFoot.git
cd StatFoot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 📦 Model Setup

StatFoot requires compatible trained model weights for its detection and pitch-analysis workflows.

The following model files are expected in the `data/` directory:

```text
data/
├── football-ball-detection.pt
├── football-pitch-detection.pt
└── football-player-detection.pt
```

**Note:** Model weights are not included in this GitHub repository because of file-size considerations.

Use the project's model setup scripts or obtain the compatible trained weights separately and place them in the `data/` directory.

Review the model and dataset licenses before redistributing any downloaded weights.

## ▶️ Running StatFoot

### Option 1: Launch the web application

```bash
python server.py
```

Open your browser:

```text
http://127.0.0.1:8000
```

### Option 2: Run the command-line pipeline

```bash
python run.py match.mp4 --sport football --out outputs
```

For workflows requiring specific trained weights:

```bash
python run.py match.mp4 --sport football \
    --det-weights path/to/player-model.pt \
    --pitch-weights path/to/pitch-model.pt \
    --out outputs
```

Check the available command-line options using:

```bash
python run.py --help
```

## 📊 Analysis Outputs

Depending on the selected analysis workflow, StatFoot can generate:

| Output | Description |
|---|---|
| `annotated.mp4` | Video with detection and tracking annotations |
| `minimap.mp4` | Top-down pitch visualization |
| `player_stats.csv` | Player statistics |
| `team_shape.csv` | Team positioning and shape information |
| `heatmap_team0.png` | Team 0 activity heatmap |
| `heatmap_team1.png` | Team 1 activity heatmap |
| `report.json` | Structured match analytics |
| `tracks.json` | Player tracking information |

## 🧪 Testing

Run the project's core tests using:

```bash
pytest -q tests
```

## 🎯 Project Objectives

- Apply deep learning to real-world football match analysis.
- Automate player and ball detection.
- Analyze player movement and team positioning.
- Transform video-based observations into structured analytics.
- Explore computer vision applications in sports technology.

## ⚠️ Limitations

- Detection and tracking accuracy depend on model quality and video conditions.
- Broadcast camera angles may hide players or the ball.
- Formation analysis depends on the number of visible players.
- Camera-motion estimation and pitch calibration may introduce positional errors.
- Possession and passing analysis use heuristic logic and should not be treated as official match-event data.
- Reliable performance evaluation requires suitable trained weights and ground-truth datasets.

## 🔮 Future Improvements

- Jersey number recognition.
- Improved player re-identification.
- More accurate ball tracking.
- Advanced tactical analysis.
- Player trajectory prediction.
- Improved pitch calibration.
- Expanded support for additional sports.

## 👨‍💻 Author

**Aswin Manoj**

- GitHub: [@AswinManoj10](https://github.com/AswinManoj10)
- Project: [StatFoot](https://github.com/AswinManoj10/StatFoot)

---

*StatFoot – Bringing AI-powered insights to football analytics.*