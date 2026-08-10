# Capstone — Road Hazard Detection System

A real-time road hazard detection system combining three YOLO models:
- 💧 **Waterlogging** detection (`waterlogging.pt`)
- 🕳️ **Pothole** detection (YOLOv8m fine-tuned)
- 🚧 **Obstacle** detection (cone / barrel / barrier)

## Features
- Upload any road image → detect all hazards with bounding boxes
- Cross-model NMS to eliminate duplicate/overlapping detections
- Radius-based risk clustering on map (HIGH / MEDIUM / LOW)
- Live camera mode with real-time detection
- DBSCAN clustering map of historical pothole GPS data

## Project Structure
```
├── api.py                  # FastAPI backend (3-model inference + NMS)
├── src/inference.py        # Pothole model inference helper
├── requirements.txt        # Python dependencies
├── start_server.bat        # One-click server launcher (Windows)
├── pothole-map/            # React + Leaflet frontend
│   ├── src/App.jsx
│   ├── src/LiveCameraPage.jsx
│   └── src/styles.css
├── train_obstacle.py       # Obstacle model training script
└── convert_to_yolo.py      # Dataset conversion utility
```

## Setup

### 1. Download model weights from Google Drive

🔗 **[Download all model files here](https://drive.google.com/drive/folders/1PaWvZtGTgQNOGRUGz6XBKl1FErj-6QJw?usp=sharing)**
Place them as:
```
waterlogging.pt                          ← project root
yolov8m.pt                               ← project root (base model)
runs/detect/pothole_v8m_final/weights/best.pt   ← pothole model
runs/obstacle/obstacle_v8m/weights/best.pt      ← obstacle model
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Build the frontend
```bash
cd pothole-map
npm install
npm run build
cd ..
```

### 4. Run the server
```bash
python api.py
# OR double-click start_server.bat
```
Visit: http://localhost:8000

## API Endpoints
| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Upload image → all detections (JSON) |
| `/health`  | GET  | Model load status |
| `/docs`    | GET  | Swagger UI |

## Detection Order
1. 💧 Waterlogging model (highest priority)
2. 🕳️ Pothole model
3. 🚧 Obstacle model (cone / barrel / barrier)

Cross-model NMS removes overlapping redundant boxes automatically.
