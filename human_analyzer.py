"""
Human Analyzer Module - Age, Gender, and Emotion Detection
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
from deepface import DeepFace
from config import ENABLE_HUMAN_ANALYSIS, HUMAN_ANALYSIS_BACKEND, HUMAN_ANALYSIS_MODEL
import warnings
warnings.filterwarnings('ignore')


class HumanAnalyzer:
    """
    Advanced human analysis using DeepFace for age, gender, and emotion detection
    """
    
    def __init__(self, backend=HUMAN_ANALYSIS_BACKEND, model=HUMAN_ANALYSIS_MODEL):
        """
        Initialize human analyzer
        
        Args:
            backend: Backend for face detection ('opencv', 'ssd', 'dlib', 'mtcnn')
            model: Model for analysis ('VGG-Face', 'Facenet', 'OpenFace', etc.)
        """
        self.backend = backend
        self.model = model
        self.enabled = ENABLE_HUMAN_ANALYSIS
        
    def analyze_face(self, frame: np.ndarray, bbox: List[int]) -> Optional[Dict]:
        """
        Analyze human face for age, gender, and emotion
        
        Args:
            frame: Input frame (BGR format)
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Dictionary with analysis results or None if analysis fails
        """
        if not self.enabled:
            return None
        
        try:
            x1, y1, x2, y2 = bbox
            
            # Extract face region with padding
            padding = 20
            h, w = frame.shape[:2]
            face_x1 = max(0, x1 - padding)
            face_y1 = max(0, y1 - padding)
            face_x2 = min(w, x2 + padding)
            face_y2 = min(h, y2 + padding)
            
            face_region = frame[face_y1:face_y2, face_x1:face_x2]
            
            if face_region.size == 0:
                return None
            
            # Run DeepFace analysis
            result = DeepFace.analyze(
                face_region,
                actions=['age', 'gender', 'emotion'],
                enforce_detection=False,
                silent=True,
                detector_backend=self.backend
            )
            
            # Handle both single dict and list results
            if isinstance(result, list):
                result = result[0]
            
            analysis = {
                'age': int(result.get('age', 0)),
                'gender': result.get('dominant_gender', 'Unknown'),
                'emotion': result.get('dominant_emotion', 'Unknown'),
                'gender_confidence': result.get('gender', {}).get(result.get('dominant_gender', ''), 0.0),
                'emotion_confidence': result.get('emotion', {}).get(result.get('dominant_emotion', ''), 0.0)
            }
            
            return analysis
            
        except Exception as e:
            # Silently fail if face analysis fails (face not detected, etc.)
            return None
    
    def analyze_multiple_faces(self, frame: np.ndarray, detections: List[Dict]) -> List[Dict]:
        """
        Analyze multiple human faces in frame
        
        Args:
            frame: Input frame
            detections: List of person detections
            
        Returns:
            List of detections with added analysis data
        """
        analyzed_detections = []
        
        for det in detections:
            if det['class_name'] == 'person':
                analysis = self.analyze_face(frame, det['bbox'])
                if analysis:
                    det['human_analysis'] = analysis
            analyzed_detections.append(det)
        
        return analyzed_detections
    
    def get_analysis_text(self, analysis: Dict) -> str:
        """
        Format analysis results as readable text
        
        Args:
            analysis: Analysis dictionary
            
        Returns:
            Formatted text string
        """
        if not analysis:
            return ""
        
        parts = []
        
        if 'age' in analysis:
            parts.append(f"Age: {analysis['age']}")
        
        if 'gender' in analysis:
            gender = analysis['gender']
            parts.append(f"Gender: {gender}")
        
        if 'emotion' in analysis:
            emotion = analysis['emotion']
            parts.append(f"Emotion: {emotion}")
        
        return ", ".join(parts)
    
    def draw_analysis(self, frame: np.ndarray, detection: Dict) -> np.ndarray:
        """
        Draw human analysis results on frame
        
        Args:
            frame: Input frame
            detection: Detection with human_analysis field
            
        Returns:
            Frame with analysis text drawn
        """
        if 'human_analysis' not in detection:
            return frame
        
        x1, y1, x2, y2 = detection['bbox']
        analysis = detection['human_analysis']
        
        # Get analysis text
        analysis_text = self.get_analysis_text(analysis)
        
        if not analysis_text:
            return frame
        
        # Calculate text size
        (text_width, text_height), baseline = cv2.getTextSize(
            analysis_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        
        # Draw background for text
        cv2.rectangle(
            frame,
            (x1, y2 + 5),
            (x1 + text_width + 10, y2 + text_height + baseline + 10),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            analysis_text,
            (x1 + 5, y2 + text_height + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        return frame
