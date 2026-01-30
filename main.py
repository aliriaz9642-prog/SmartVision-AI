"""
Main Application - Open Vision Object Detection System
Professional real-time object detection with human analysis and voice output
"""

import sys
import time
from camera_module import CameraFeed
from detector_module import ObjectDetector
from human_analyzer import HumanAnalyzer
from object_analyzer import ObjectAnalyzer
from voice_module import VoiceAnnouncer
from data_logger import DataLogger
from gui_dashboard import Dashboard
from config import *


class ObjectDetectionSystem:
    """
    Main orchestrator for the object detection system
    """
    
    def __init__(self):
        """Initialize all system components"""
        print("=" * 60)
        print("Open Vision Object Detection System")
        print("Initializing components...")
        print("=" * 60)
        
        # Initialize components
        self.camera = CameraFeed()
        self.detector = ObjectDetector()
        self.human_analyzer = HumanAnalyzer()
        self.object_analyzer = ObjectAnalyzer()
        self.voice_announcer = VoiceAnnouncer()
        self.data_logger = DataLogger()
        self.dashboard = Dashboard()
        
        # System state
        self.running = False
        self.frame_number = 0
        
        print("\nSystem initialized successfully!")
        print(f"Voice output: {'Enabled' if ENABLE_VOICE_OUTPUT else 'Disabled'}")
        print(f"Human analysis: {'Enabled' if ENABLE_HUMAN_ANALYSIS else 'Disabled'}")
        print(f"Data logging: {'Enabled' if ENABLE_LOGGING else 'Disabled'}")
        print("=" * 60)
    
    def initialize(self) -> bool:
        """
        Initialize all system components
        
        Returns:
            True if initialization successful, False otherwise
        """
        # Initialize camera
        if not self.camera.initialize():
            print("ERROR: Failed to initialize camera")
            return False
        
        # Load detection model
        if not self.detector.load_model():
            print("ERROR: Failed to load detection model")
            return False
        
        print("\nAll components initialized successfully!")
        return True
    
    def process_frame(self, frame):
        """
        Process a single frame through the detection pipeline
        
        Args:
            frame: Input frame
            
        Returns:
            Processed frame with detections
        """
        # Step 1: Object Detection
        detections = self.detector.detect(frame)
        
        if not detections:
            return frame
        
        # Step 2: Object Attribute Analysis
        frame_shape = frame.shape[:2]
        analyzed_detections = []
        for det in detections:
            analyzed_det = self.object_analyzer.analyze_object(frame, det, frame_shape)
            analyzed_detections.append(analyzed_det)
        
        # Step 3: Human Analysis (for person detections)
        if ENABLE_HUMAN_ANALYSIS:
            analyzed_detections = self.human_analyzer.analyze_multiple_faces(
                frame, analyzed_detections
            )
        
        # Step 4: Draw detections
        output_frame = self.detector.draw_detections(frame, analyzed_detections, SHOW_CONFIDENCE)
        
        # Step 5: Draw human analysis results
        if ENABLE_HUMAN_ANALYSIS:
            for det in analyzed_detections:
                if 'human_analysis' in det:
                    output_frame = self.human_analyzer.draw_analysis(output_frame, det)
        
        # Step 6: Voice announcements
        self.voice_announcer.announce_detections(analyzed_detections, self.frame_number)
        
        # Step 7: Data logging
        self.data_logger.log_detections(analyzed_detections, self.frame_number)
        
        return output_frame, analyzed_detections
    
    def run(self):
        """Main execution loop"""
        if not self.initialize():
            print("Failed to initialize system. Exiting...")
            return
        
        self.running = True
        print("\n" + "=" * 60)
        print("System running. Press 'q' to quit, 's' for statistics")
        print("=" * 60 + "\n")
        
        try:
            while self.running:
                # Read frame from camera
                ret, frame = self.camera.read_frame()
                
                if not ret:
                    print("Failed to read frame from camera")
                    break
                
                # Process frame
                processed_frame, detections = self.process_frame(frame)
                
                # Get statistics
                stats = self.data_logger.get_statistics()
                
                # Update dashboard
                display_frame = self.dashboard.update_frame(processed_frame, detections, stats)
                
                # Show frame
                self.dashboard.show(display_frame)
                
                # Handle keyboard input
                key = self.dashboard.wait_key(1)
                
                if key == ord('q'):
                    print("\nQuitting...")
                    break
                elif key == ord('s'):
                    self._show_statistics()
                elif key == ord(' '):  # Spacebar to pause
                    print("Paused. Press spacebar again to resume.")
                    while True:
                        key = self.dashboard.wait_key(0)
                        if key == ord(' '):
                            break
                        elif key == ord('q'):
                            self.running = False
                            break
                
                self.frame_number += 1
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"\nError during execution: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()
    
    def _show_statistics(self):
        """Display system statistics"""
        stats = self.data_logger.get_statistics()
        print("\n" + "=" * 60)
        print("SYSTEM STATISTICS")
        print("=" * 60)
        print(f"Total frames processed: {self.frame_number}")
        print(f"Current FPS: {self.dashboard.fps:.2f}")
        print(f"Log file: {stats.get('log_file', 'N/A')}")
        
        if 'total_detections' in stats:
            print(f"\nTotal detections logged: {stats['total_detections']}")
            print(f"Total frames logged: {stats['total_frames']}")
            
            if 'class_counts' in stats:
                print("\nDetection counts by class:")
                for class_name, count in sorted(
                    stats['class_counts'].items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )[:10]:
                    print(f"  {class_name}: {count}")
        
        print("=" * 60 + "\n")
    
    def cleanup(self):
        """Cleanup all resources"""
        print("\nCleaning up resources...")
        self.running = False
        self.camera.release()
        self.voice_announcer.cleanup()
        self.dashboard.cleanup()
        print("Cleanup complete. Goodbye!")


def main():
    """Main entry point"""
    try:
        system = ObjectDetectionSystem()
        system.run()
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
