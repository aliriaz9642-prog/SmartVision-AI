# Open Vision Object Detection System

A professional, real-time object detection system with advanced features including human analysis, voice output, and comprehensive data logging.

## Features

- **Real-time Object Detection**: YOLOv8-based detection with high accuracy
- **Human Analysis**: Age, gender, and emotion detection using DeepFace
- **Object Attributes**: Color, size, and type classification
- **Voice Output**: Text-to-speech announcements of detected objects
- **Data Logging**: JSON/CSV logging of all detections
- **Professional GUI**: Real-time dashboard with statistics and visualization
- **Optimized Performance**: GPU support and real-time processing

## Requirements

- Python 3.8 or higher
- Webcam or camera device
- CUDA-capable GPU (optional, but recommended for better performance)

## Installation

1. **Clone or download this repository**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download YOLOv8 model** (automatically downloaded on first run):
   - The system will automatically download the YOLOv8 model on first execution
   - Model size can be configured in `config.py` (options: 'n', 's', 'm', 'l', 'x')

## Usage

### Basic Usage

Run the main application:
```bash
python main.py
```

### Controls

- **'q'**: Quit the application
- **'s'**: Show statistics
- **Spacebar**: Pause/resume detection

### Configuration

Edit `config.py` to customize:

- Camera settings (index, resolution, FPS)
- Detection thresholds (confidence, IOU)
- Model size (nano to xlarge)
- Voice output settings
- Logging preferences
- Display settings

## Project Structure

```
.
├── main.py                 # Main application orchestrator
├── config.py               # Configuration settings
├── camera_module.py        # Camera feed handler
├── detector_module.py      # YOLOv8 object detector
├── human_analyzer.py       # Human analysis (age/gender/emotion)
├── object_analyzer.py      # Object attribute analysis
├── voice_module.py         # Text-to-speech announcer
├── data_logger.py          # Data logging (JSON/CSV)
├── gui_dashboard.py        # GUI dashboard
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Output

### Logs

Detection data is saved to the `logs/` directory:
- **JSON format**: Structured data with all detection details
- **CSV format**: Tabular data for easy analysis

### Output Directory

Processed frames and outputs are saved to `outputs/` directory (if enabled).

## Performance Optimization

### GPU Acceleration

The system automatically uses GPU if available. To force CPU mode, edit `config.py`:
```python
USE_GPU = False
```

### Model Selection

Choose appropriate model size based on your hardware:
- **nano (n)**: Fastest, lowest accuracy (mobile devices)
- **small (s)**: Balanced (recommended for most systems)
- **medium (m)**: Higher accuracy
- **large (l)**: Very high accuracy
- **xlarge (x)**: Maximum accuracy (requires powerful GPU)

## Advanced Features

### Multi-Camera Support

To use multiple cameras, modify `camera_module.py` to support multiple camera indices.

### Low-Light Detection

For low-light environments, consider:
- Using larger YOLOv8 models
- Adding image preprocessing (histogram equalization)
- Using cameras with better low-light capabilities

### Edge Deployment

For edge deployment:
- Use YOLOv8 nano model
- Disable human analysis (computationally expensive)
- Reduce frame resolution
- Use CPU optimization flags

## Troubleshooting

### Camera Not Detected

- Check camera index in `config.py` (try 0, 1, 2, etc.)
- Ensure camera is not being used by another application
- On Linux, check camera permissions

### Low FPS

- Reduce model size (use 'n' or 's' instead of 'l' or 'x')
- Reduce camera resolution
- Disable human analysis
- Use GPU acceleration

### Voice Output Not Working

- On Linux, install `espeak` or `festival`
- On Windows, ensure SAPI5 voices are available
- Check `pyttsx3` installation

### Out of Memory Errors

- Use smaller model size
- Reduce batch size in `config.py`
- Reduce frame resolution

## Model Information

### YOLOv8

- **Dataset**: COCO (80 classes)
- **License**: AGPL-3.0
- **Source**: Ultralytics

### DeepFace

- **Purpose**: Human analysis (age, gender, emotion)
- **License**: MIT
- **Source**: Serengil/DeepFace

## License

This project is provided as-is for educational and research purposes.

## Contributing

Contributions are welcome! Please ensure code follows professional standards and includes appropriate documentation.

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review configuration in `config.py`
3. Check system requirements

## Future Enhancements

- Multi-camera support
- Object tracking across frames
- Custom model training
- Cloud deployment options
- Mobile app integration
- Real-time alerting system

---

**Built with**: Python, OpenCV, YOLOv8, PyTorch, DeepFace, and modern AI/ML best practices.
