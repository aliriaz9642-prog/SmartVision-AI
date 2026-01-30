"""
Configuration file for Open Vision Object Detection System
Centralized configuration for easy customization
"""

import os

# Camera Settings
CAMERA_INDEX = 0  # Default camera (0 for primary webcam)
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FPS_TARGET = 30

# Detection Settings
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for detections
IOU_THRESHOLD = 0.45  # Intersection over Union threshold for NMS
MODEL_SIZE = 'n'  # YOLOv8 model size: n (nano), s (small), m (medium), l (large), x (xlarge)

# Human Analysis Settings
ENABLE_HUMAN_ANALYSIS = True  # Enable age/gender/emotion detection
HUMAN_ANALYSIS_BACKEND = 'opencv'  # Options: 'opencv', 'ssd', 'dlib', 'mtcnn'
HUMAN_ANALYSIS_MODEL = 'VGG-Face'  # Options: 'VGG-Face', 'Facenet', 'OpenFace', etc.

# Voice Settings
ENABLE_VOICE_OUTPUT = True
VOICE_RATE = 150  # Speech rate (words per minute)
VOICE_VOLUME = 0.8  # Volume level (0.0 to 1.0)
VOICE_ENGINE = 'pyttsx3'  # Options: 'pyttsx3' (offline), 'gtts' (online)

# Data Logging
ENABLE_LOGGING = True
LOG_FORMAT = 'json'  # Options: 'json', 'csv'
LOG_DIRECTORY = 'logs'
LOG_FRAME_INTERVAL = 30  # Log every N frames (1 = every frame, 30 = once per second at 30fps)

# Display Settings
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
SHOW_CONFIDENCE = True
SHOW_FPS = True
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Object Classes of Interest (COCO dataset classes)
PERSON_CLASS_ID = 0
INTERESTING_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

# Color Palette for Bounding Boxes (BGR format for OpenCV)
COLORS = {
    'person': (0, 255, 0),      # Green
    'vehicle': (255, 0, 0),     # Blue
    'animal': (0, 165, 255),    # Orange
    'default': (255, 255, 0),   # Cyan
}

# Performance Optimization
USE_GPU = True  # Use GPU if available
BATCH_SIZE = 1  # Batch size for inference
HALF_PRECISION = False  # Use FP16 for faster inference (requires GPU)

# Paths
MODEL_DIR = 'models'
OUTPUT_DIR = 'outputs'
os.makedirs(LOG_DIRECTORY, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
