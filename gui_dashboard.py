"""
GUI Dashboard Module - Professional visualization interface
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
import time
from config import (
    DISPLAY_WIDTH, DISPLAY_HEIGHT, SHOW_CONFIDENCE, SHOW_FPS,
    FONT_SCALE, FONT_THICKNESS
)


class Dashboard:
    """
    Professional GUI dashboard for real-time visualization
    """
    
    def __init__(self, window_name="Open Vision Object Detection System"):
        """
        Initialize dashboard
        
        Args:
            window_name: Name of the window
        """
        self.window_name = window_name
        self.frame_count = 0
        self.fps = 0
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.last_fps_update = time.time()
        
        # Create window
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    
    def update_frame(self, frame: np.ndarray, detections: List[Dict], 
                    stats: Optional[Dict] = None) -> np.ndarray:
        """
        Update dashboard with new frame and detections
        
        Args:
            frame: Input frame
            detections: List of detections
            stats: Optional statistics dictionary
            
        Returns:
            Display frame with overlays
        """
        display_frame = frame.copy()
        
        # Calculate FPS
        self._update_fps()
        
        # Draw FPS
        if SHOW_FPS:
            fps_text = f"FPS: {self.fps:.1f}"
            cv2.putText(
                display_frame,
                fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        
        # Draw timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            display_frame,
            timestamp,
            (10, display_frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        # Draw detection count
        detection_count_text = f"Detections: {len(detections)}"
        cv2.putText(
            display_frame,
            detection_count_text,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        
        # Draw statistics panel
        if stats:
            self._draw_stats_panel(display_frame, stats, detections)
        
        self.frame_count += 1
        
        return display_frame
    
    def _update_fps(self):
        """Update FPS calculation"""
        self.fps_frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.last_fps_update
        
        if elapsed >= 1.0:  # Update FPS every second
            self.fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.last_fps_update = current_time
    
    def _draw_stats_panel(self, frame: np.ndarray, stats: Dict, detections: List[Dict]):
        """
        Draw statistics panel on frame
        
        Args:
            frame: Input frame
            stats: Statistics dictionary
            detections: List of detections
        """
        # Create semi-transparent overlay
        overlay = frame.copy()
        panel_height = 150
        panel_width = 300
        panel_x = frame.shape[1] - panel_width - 10
        panel_y = 10
        
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (0, 0, 0),
            -1
        )
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw statistics text
        y_offset = panel_y + 25
        line_height = 20
        
        # Title
        cv2.putText(
            frame,
            "Statistics",
            (panel_x + 10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )
        
        y_offset += line_height + 5
        
        # Detection count by class
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Show top 5 classes
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        
        for class_name, count in sorted_classes:
            text = f"{class_name}: {count}"
            cv2.putText(
                frame,
                text,
                (panel_x + 10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1
            )
            y_offset += line_height
    
    def show(self, frame: np.ndarray):
        """
        Display frame in window
        
        Args:
            frame: Frame to display
        """
        cv2.imshow(self.window_name, frame)
    
    def wait_key(self, delay=1) -> int:
        """
        Wait for key press
        
        Args:
            delay: Delay in milliseconds
            
        Returns:
            Key code
        """
        return cv2.waitKey(delay) & 0xFF
    
    def cleanup(self):
        """Cleanup dashboard resources"""
        cv2.destroyAllWindows()
