"""
Object Detection Module - YOLOv8 based detection system
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple
import torch
from config import (
    CONFIDENCE_THRESHOLD, IOU_THRESHOLD, MODEL_SIZE, USE_GPU,
    PERSON_CLASS_ID, INTERESTING_CLASSES, COLORS
)


class ObjectDetector:
    """
    Professional object detector using YOLOv8
    """
    
    def __init__(self, model_size=MODEL_SIZE, confidence_threshold=CONFIDENCE_THRESHOLD):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_size: Model size ('n', 's', 'm', 'l', 'x')
            confidence_threshold: Minimum confidence for detections
        """
        self.model_size = model_size
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = 'cuda' if USE_GPU and torch.cuda.is_available() else 'cpu'
        self.class_names = []
        
    def load_model(self):
        """Load YOLOv8 model"""
        try:
            model_name = f'yolov8{self.model_size}.pt'
            print(f"Loading YOLOv8 model: {model_name} on {self.device}")
            
            self.model = YOLO(model_name)
            self.model.to(self.device)
            
            # Get class names
            self.class_names = self.model.names
            
            print(f"Model loaded successfully. Classes: {len(self.class_names)}")
            print(f"Device: {self.device}")
            
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of detection dictionaries with keys:
            - class_id: Class ID
            - class_name: Class name
            - confidence: Confidence score
            - bbox: Bounding box [x1, y1, x2, y2]
            - center: Center point (x, y)
            - area: Bounding box area
        """
        if self.model is None:
            return []
        
        try:
            # Run inference
            results = self.model(frame, conf=self.confidence_threshold, iou=IOU_THRESHOLD, verbose=False)
            
            detections = []
            
            if results and len(results) > 0:
                result = results[0]
                
                # Extract detections
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    # Get box coordinates
                    box = boxes.xyxy[i].cpu().numpy()
                    x1, y1, x2, y2 = box.astype(int)
                    
                    # Get class and confidence
                    class_id = int(boxes.cls[i].cpu().numpy())
                    confidence = float(boxes.conf[i].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    # Calculate center and area
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    area = (x2 - x1) * (y2 - y1)
                    
                    detection = {
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2],
                        'center': (center_x, center_y),
                        'area': area
                    }
                    
                    detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"Error during detection: {e}")
            return []
    
    def is_person(self, detection: Dict) -> bool:
        """Check if detection is a person"""
        return detection['class_id'] == PERSON_CLASS_ID
    
    def get_color_for_class(self, class_name: str) -> Tuple[int, int, int]:
        """Get color for bounding box based on class"""
        if class_name == 'person':
            return COLORS['person']
        elif class_name in ['car', 'bus', 'truck', 'motorcycle', 'bicycle']:
            return COLORS['vehicle']
        elif class_name in ['cat', 'dog', 'bird', 'horse', 'cow', 'sheep', 'elephant', 'bear', 'zebra', 'giraffe']:
            return COLORS['animal']
        else:
            return COLORS['default']
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict], 
                       show_confidence=True) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input frame
            detections: List of detections
            show_confidence: Whether to show confidence scores
            
        Returns:
            Frame with drawn detections
        """
        output_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']
            color = self.get_color_for_class(class_name)
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            label = class_name
            if show_confidence:
                label += f' {confidence:.2f}'
            
            # Calculate text size
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                output_frame,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                output_frame,
                label,
                (x1, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return output_frame
