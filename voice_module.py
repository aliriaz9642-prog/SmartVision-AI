"""
Voice Output Module - Text-to-Speech for object announcements
"""

import pyttsx3
import threading
from queue import Queue
from typing import List, Dict
from config import ENABLE_VOICE_OUTPUT, VOICE_RATE, VOICE_VOLUME, VOICE_ENGINE
import time


class VoiceAnnouncer:
    """
    Professional voice announcer with queue-based processing
    """
    
    def __init__(self, rate=VOICE_RATE, volume=VOICE_VOLUME, engine=VOICE_ENGINE):
        """
        Initialize voice announcer
        
        Args:
            rate: Speech rate (words per minute)
            volume: Volume level (0.0 to 1.0)
            engine: TTS engine ('pyttsx3' or 'gtts')
        """
        self.rate = rate
        self.volume = volume
        self.engine_name = engine
        self.enabled = ENABLE_VOICE_OUTPUT
        self.tts_engine = None
        self.announcement_queue = Queue()
        self.is_speaking = False
        self.last_announcement_time = {}
        self.announcement_cooldown = 3.0  # Seconds between same announcements
        
        if self.enabled:
            self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize TTS engine"""
        try:
            if self.engine_name == 'pyttsx3':
                self.tts_engine = pyttsx3.init()
                
                # Set properties
                self.tts_engine.setProperty('rate', self.rate)
                self.tts_engine.setProperty('volume', self.volume)
                
                # Try to set a better voice (if available)
                voices = self.tts_engine.getProperty('voices')
                if voices:
                    # Prefer female voice if available
                    for voice in voices:
                        if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                            self.tts_engine.setProperty('voice', voice.id)
                            break
                
                print("Voice engine initialized: pyttsx3")
            else:
                print(f"Voice engine {self.engine_name} not yet implemented, using pyttsx3")
                self._initialize_engine()  # Fallback to pyttsx3
                
        except Exception as e:
            print(f"Error initializing voice engine: {e}")
            self.enabled = False
    
    def announce(self, text: str, priority=False):
        """
        Add announcement to queue
        
        Args:
            text: Text to announce
            priority: If True, skip cooldown check
        """
        if not self.enabled or not text:
            return
        
        # Check cooldown
        current_time = time.time()
        if not priority and text in self.last_announcement_time:
            if current_time - self.last_announcement_time[text] < self.announcement_cooldown:
                return
        
        # Add to queue
        self.announcement_queue.put(text)
        self.last_announcement_time[text] = current_time
        
        # Start processing if not already running
        if not self.is_speaking:
            self._process_queue()
    
    def _process_queue(self):
        """Process announcement queue in background thread"""
        def speak():
            self.is_speaking = True
            while not self.announcement_queue.empty():
                try:
                    text = self.announcement_queue.get(timeout=0.1)
                    if self.tts_engine:
                        self.tts_engine.say(text)
                        self.tts_engine.runAndWait()
                except:
                    break
            self.is_speaking = False
        
        thread = threading.Thread(target=speak, daemon=True)
        thread.start()
    
    def announce_detections(self, detections: List[Dict], frame_number: int = 0):
        """
        Announce detected objects
        
        Args:
            detections: List of detections
            frame_number: Current frame number (for throttling)
        """
        if not self.enabled or not detections:
            return
        
        # Throttle announcements (every 30 frames = ~1 second at 30fps)
        if frame_number % 30 != 0:
            return
        
        # Group detections by class
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            if class_name not in class_counts:
                class_counts[class_name] = 0
            class_counts[class_name] += 1
        
        # Create announcement text
        announcements = []
        for class_name, count in class_counts.items():
            if count == 1:
                announcements.append(f"{class_name} detected")
            else:
                announcements.append(f"{count} {class_name}s detected")
        
        if announcements:
            text = ". ".join(announcements)
            self.announce(text)
    
    def announce_human_analysis(self, detection: Dict):
        """
        Announce human analysis results
        
        Args:
            detection: Detection with human_analysis field
        """
        if not self.enabled or 'human_analysis' not in detection:
            return
        
        analysis = detection['human_analysis']
        parts = []
        
        if 'age' in analysis:
            parts.append(f"Age {analysis['age']}")
        
        if 'gender' in analysis:
            parts.append(f"{analysis['gender']}")
        
        if 'emotion' in analysis:
            parts.append(f"{analysis['emotion']} emotion")
        
        if parts:
            text = "Person detected: " + ", ".join(parts)
            self.announce(text, priority=True)
    
    def cleanup(self):
        """Cleanup voice engine"""
        if self.tts_engine:
            try:
                self.tts_engine.stop()
            except:
                pass
