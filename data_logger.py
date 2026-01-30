"""
Data Logger Module - Save detection data to JSON/CSV
"""

import json
import csv
import os
from datetime import datetime
from typing import List, Dict
from config import ENABLE_LOGGING, LOG_FORMAT, LOG_DIRECTORY, LOG_FRAME_INTERVAL


class DataLogger:
    """
    Professional data logger for detection results
    """
    
    def __init__(self, log_format=LOG_FORMAT, log_dir=LOG_DIRECTORY):
        """
        Initialize data logger
        
        Args:
            log_format: Log format ('json' or 'csv')
            log_dir: Directory for log files
        """
        self.log_format = log_format
        self.log_dir = log_dir
        self.enabled = ENABLE_LOGGING
        self.frame_count = 0
        self.detection_history = []
        
        # Create log directory
        os.makedirs(log_dir, exist_ok=True)
        
        # Create log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if log_format == 'json':
            self.log_file = os.path.join(log_dir, f"detections_{timestamp}.json")
            self._initialize_json_log()
        else:
            self.log_file = os.path.join(log_dir, f"detections_{timestamp}.csv")
            self._initialize_csv_log()
    
    def _initialize_json_log(self):
        """Initialize JSON log file"""
        with open(self.log_file, 'w') as f:
            json.dump([], f)
    
    def _initialize_csv_log(self):
        """Initialize CSV log file with headers"""
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'frame_number', 'class_name', 'class_id', 'confidence',
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 'center_x', 'center_y',
                'area', 'color', 'size_category', 'age', 'gender', 'emotion'
            ])
    
    def log_detections(self, detections: List[Dict], frame_number: int):
        """
        Log detections for current frame
        
        Args:
            detections: List of detections
            frame_number: Current frame number
        """
        if not self.enabled:
            return
        
        # Throttle logging based on interval
        if frame_number % LOG_FRAME_INTERVAL != 0:
            return
        
        timestamp = datetime.now().isoformat()
        
        if self.log_format == 'json':
            self._log_json(detections, frame_number, timestamp)
        else:
            self._log_csv(detections, frame_number, timestamp)
    
    def _log_json(self, detections: List[Dict], frame_number: int, timestamp: str):
        """Log to JSON file"""
        try:
            # Read existing data
            with open(self.log_file, 'r') as f:
                data = json.load(f)
            
            # Prepare frame data
            frame_data = {
                'timestamp': timestamp,
                'frame_number': frame_number,
                'detections': []
            }
            
            for det in detections:
                detection_entry = {
                    'class_name': det['class_name'],
                    'class_id': det['class_id'],
                    'confidence': det['confidence'],
                    'bbox': det['bbox'],
                    'center': det['center'],
                    'area': det['area']
                }
                
                # Add optional fields
                if 'color' in det:
                    detection_entry['color'] = det['color']['dominant_color']
                
                if 'size' in det:
                    detection_entry['size_category'] = det['size']['size_category']
                    detection_entry['relative_size_percent'] = det['size']['relative_size_percent']
                
                if 'human_analysis' in det:
                    detection_entry['human_analysis'] = det['human_analysis']
                
                frame_data['detections'].append(detection_entry)
            
            # Append to data
            data.append(frame_data)
            
            # Write back
            with open(self.log_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            print(f"Error logging to JSON: {e}")
    
    def _log_csv(self, detections: List[Dict], frame_number: int, timestamp: str):
        """Log to CSV file"""
        try:
            with open(self.log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                
                for det in detections:
                    row = [
                        timestamp,
                        frame_number,
                        det['class_name'],
                        det['class_id'],
                        det['confidence'],
                        det['bbox'][0],  # x1
                        det['bbox'][1],  # y1
                        det['bbox'][2],  # x2
                        det['bbox'][3],  # y2
                        det['center'][0],  # center_x
                        det['center'][1],  # center_y
                        det['area'],
                        det.get('color', {}).get('dominant_color', ''),
                        det.get('size', {}).get('size_category', ''),
                        det.get('human_analysis', {}).get('age', ''),
                        det.get('human_analysis', {}).get('gender', ''),
                        det.get('human_analysis', {}).get('emotion', '')
                    ]
                    writer.writerow(row)
                    
        except Exception as e:
            print(f"Error logging to CSV: {e}")
    
    def get_statistics(self) -> Dict:
        """
        Get detection statistics
        
        Returns:
            Dictionary with statistics
        """
        if self.log_format == 'json':
            try:
                with open(self.log_file, 'r') as f:
                    data = json.load(f)
                
                total_frames = len(data)
                total_detections = sum(len(frame['detections']) for frame in data)
                
                class_counts = {}
                for frame in data:
                    for det in frame['detections']:
                        class_name = det['class_name']
                        class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
                return {
                    'total_frames': total_frames,
                    'total_detections': total_detections,
                    'class_counts': class_counts,
                    'log_file': self.log_file
                }
            except:
                return {}
        else:
            return {'log_file': self.log_file}
