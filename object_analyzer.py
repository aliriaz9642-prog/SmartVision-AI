"""
Object Attribute Analyzer - Color, Size, and Type Analysis
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter


class ObjectAnalyzer:
    """
    Analyze object attributes: color, size, and type classification
    """
    
    def __init__(self):
        """Initialize object analyzer"""
        pass
    
    def extract_color(self, frame: np.ndarray, bbox: List[int]) -> Dict[str, any]:
        """
        Extract dominant color from object region
        
        Args:
            frame: Input frame (BGR format)
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Dictionary with color information
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        
        # Ensure bbox is within frame bounds
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        if x2 <= x1 or y2 <= y1:
            return {'dominant_color': 'Unknown', 'rgb': (0, 0, 0)}
        
        # Extract object region
        object_region = frame[y1:y2, x1:x2]
        
        if object_region.size == 0:
            return {'dominant_color': 'Unknown', 'rgb': (0, 0, 0)}
        
        # Reshape to list of pixels
        pixels = object_region.reshape(-1, 3)
        
        # Calculate mean color
        mean_color = np.mean(pixels, axis=0).astype(int)
        b, g, r = mean_color
        
        # Classify color name
        color_name = self._classify_color(r, g, b)
        
        return {
            'dominant_color': color_name,
            'rgb': (int(r), int(g), int(b)),
            'bgr': (int(b), int(g), int(r))
        }
    
    def _classify_color(self, r: int, g: int, b: int) -> str:
        """
        Classify RGB color into named color
        
        Args:
            r, g, b: RGB values
            
        Returns:
            Color name string
        """
        # Simple color classification based on RGB values
        if r > 200 and g > 200 and b > 200:
            return 'White'
        elif r < 50 and g < 50 and b < 50:
            return 'Black'
        elif r > g and r > b:
            if r > 150:
                return 'Red'
            else:
                return 'Dark Red'
        elif g > r and g > b:
            if g > 150:
                return 'Green'
            else:
                return 'Dark Green'
        elif b > r and b > g:
            if b > 150:
                return 'Blue'
            else:
                return 'Dark Blue'
        elif r > 150 and g > 150:
            return 'Yellow'
        elif r > 150 and b > 150:
            return 'Magenta'
        elif g > 150 and b > 150:
            return 'Cyan'
        elif r > 100 and g > 100:
            return 'Orange'
        elif r > 100 and b > 100:
            return 'Purple'
        else:
            return 'Gray'
    
    def analyze_size(self, bbox: List[int], frame_shape: Tuple[int, int]) -> Dict[str, any]:
        """
        Analyze object size relative to frame
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            frame_shape: Frame shape (height, width)
            
        Returns:
            Dictionary with size information
        """
        x1, y1, x2, y2 = bbox
        frame_h, frame_w = frame_shape
        
        width = x2 - x1
        height = y2 - y1
        area = width * height
        frame_area = frame_w * frame_h
        
        # Calculate relative size
        relative_size = (area / frame_area) * 100 if frame_area > 0 else 0
        
        # Classify size
        if relative_size > 30:
            size_category = 'Very Large'
        elif relative_size > 15:
            size_category = 'Large'
        elif relative_size > 5:
            size_category = 'Medium'
        elif relative_size > 1:
            size_category = 'Small'
        else:
            size_category = 'Very Small'
        
        return {
            'width': width,
            'height': height,
            'area': area,
            'relative_size_percent': round(relative_size, 2),
            'size_category': size_category
        }
    
    def analyze_object(self, frame: np.ndarray, detection: Dict, 
                      frame_shape: Tuple[int, int]) -> Dict:
        """
        Complete object analysis: color, size, and type
        
        Args:
            frame: Input frame
            detection: Detection dictionary
            frame_shape: Frame shape (height, width)
            
        Returns:
            Detection dictionary with added analysis fields
        """
        bbox = detection['bbox']
        
        # Extract color
        color_info = self.extract_color(frame, bbox)
        detection['color'] = color_info
        
        # Analyze size
        size_info = self.analyze_size(bbox, frame_shape)
        detection['size'] = size_info
        
        # Type is already in detection['class_name']
        detection['type'] = detection['class_name']
        
        return detection
    
    def get_analysis_summary(self, detection: Dict) -> str:
        """
        Get formatted analysis summary text
        
        Args:
            detection: Detection with analysis fields
            
        Returns:
            Formatted summary string
        """
        parts = []
        
        if 'color' in detection:
            parts.append(f"Color: {detection['color']['dominant_color']}")
        
        if 'size' in detection:
            parts.append(f"Size: {detection['size']['size_category']}")
        
        if 'type' in detection:
            parts.append(f"Type: {detection['type']}")
        
        return ", ".join(parts)
