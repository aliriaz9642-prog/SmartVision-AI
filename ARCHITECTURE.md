# System Architecture

## Overview

The Open Vision Object Detection System is built with a modular architecture, following professional software engineering principles. Each module handles a specific responsibility, ensuring maintainability and scalability.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                      Main Application                        │
│                         (main.py)                            │
└───────────────────────┬───────────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│   Camera     │ │  Detector    │ │   Dashboard  │
│   Module     │ │   Module     │ │   Module     │
└──────┬───────┘ └──────┬───────┘ └──────────────┘
       │                │
       │                ├──────────────┐
       │                │              │
       ▼                ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  Human       │ │  Object      │ │   Voice      │
│  Analyzer    │ │  Analyzer    │ │   Module     │
└──────────────┘ └──────────────┘ └──────────────┘
                        │
                        ▼
                ┌──────────────┐
                │ Data Logger  │
                └──────────────┘
```

## Module Descriptions

### 1. Camera Module (`camera_module.py`)
**Responsibility**: Camera feed acquisition and preprocessing

**Key Features**:
- Camera initialization and configuration
- Frame capture with error handling
- Frame mirroring for better UX
- Resource management (context manager support)

**Dependencies**: OpenCV

### 2. Detector Module (`detector_module.py`)
**Responsibility**: Object detection using YOLOv8

**Key Features**:
- YOLOv8 model loading and inference
- GPU/CPU automatic selection
- Detection post-processing (NMS)
- Bounding box visualization

**Dependencies**: Ultralytics YOLOv8, PyTorch

### 3. Human Analyzer (`human_analyzer.py`)
**Responsibility**: Human face analysis (age, gender, emotion)

**Key Features**:
- Face detection and extraction
- Age estimation
- Gender classification
- Emotion recognition
- Results visualization

**Dependencies**: DeepFace

### 4. Object Analyzer (`object_analyzer.py`)
**Responsibility**: Object attribute analysis

**Key Features**:
- Dominant color extraction
- Size classification
- Type identification
- Attribute summarization

**Dependencies**: OpenCV, NumPy

### 5. Voice Module (`voice_module.py`)
**Responsibility**: Text-to-speech announcements

**Key Features**:
- Queue-based announcement system
- Cooldown mechanism to prevent spam
- Background thread processing
- Multiple TTS engine support

**Dependencies**: pyttsx3, gTTS

### 6. Data Logger (`data_logger.py`)
**Responsibility**: Detection data persistence

**Key Features**:
- JSON and CSV format support
- Timestamped logging
- Frame interval throttling
- Statistics generation

**Dependencies**: JSON, CSV (standard library)

### 7. Dashboard (`gui_dashboard.py`)
**Responsibility**: Real-time visualization

**Key Features**:
- Live camera feed display
- Detection overlay
- FPS monitoring
- Statistics panel
- Keyboard controls

**Dependencies**: OpenCV

### 8. Configuration (`config.py`)
**Responsibility**: Centralized configuration

**Key Features**:
- All system parameters in one place
- Easy customization
- Environment-specific settings

## Data Flow

1. **Frame Acquisition**: Camera module captures frame
2. **Object Detection**: Detector module identifies objects
3. **Attribute Analysis**: Object analyzer extracts color, size, type
4. **Human Analysis**: Human analyzer processes person detections
5. **Visualization**: Dashboard displays results
6. **Voice Output**: Voice module announces detections
7. **Data Logging**: Logger saves detection data

## Performance Considerations

### Optimization Strategies

1. **GPU Acceleration**: Automatic GPU detection and usage
2. **Frame Throttling**: Configurable frame processing intervals
3. **Model Selection**: Multiple model sizes for different hardware
4. **Async Processing**: Voice and logging in background threads
5. **Memory Management**: Efficient frame handling and cleanup

### Scalability

The modular design allows for:
- Easy addition of new detection models
- Multiple camera support (requires minor modifications)
- Custom analyzers and processors
- Cloud deployment (with appropriate modifications)

## Extension Points

### Adding New Detectors

1. Create new detector class following `ObjectDetector` interface
2. Implement `detect()` method
3. Update `main.py` to use new detector

### Adding New Analyzers

1. Create analyzer class
2. Implement analysis methods
3. Integrate into processing pipeline in `main.py`

### Custom Output Formats

1. Extend `DataLogger` class
2. Implement new format writer
3. Update configuration

## Security Considerations

- Camera access permissions
- Model file integrity
- Data logging privacy
- Voice output security

## Future Enhancements

- Multi-threaded frame processing
- Object tracking across frames
- Custom model training pipeline
- REST API for remote access
- Web dashboard interface
- Mobile app integration
