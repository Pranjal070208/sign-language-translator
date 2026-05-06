import pickle
import cv2
import mediapipe as mp
import numpy as np
import threading
import queue
import time
import subprocess
import platform
from collections import deque, Counter
import logging
from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum
import re

# Try to import required libraries
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
    print("✅ pyttsx3 available - Enhanced TTS enabled")
except ImportError:
    PYTTSX3_AVAILABLE = False
    print("⚠️ pyttsx3 not found - Using system TTS (install with: pip install pyttsx3)")

try:
    from gtts import gTTS
    import pygame
    import io
    import tempfile
    import os
    GTTS_AVAILABLE = True
    print("✅ Google TTS (gTTS) available - Premium quality enabled")
except ImportError:
    GTTS_AVAILABLE = False
    print("⚠️ Google TTS not found - Install with: pip install gtts pygame")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TTSState(Enum):
    IDLE = "idle"
    SPEAKING = "speaking"

@dataclass
class WordBuffer:
    """Manages word buffering and sentence construction"""
    words: deque = field(default_factory=deque)
    max_buffer_size: int = 50
    sentence_endings: set = field(default_factory=lambda: {'.', '!', '?', ';'})
    
    def add_word(self, word: str) -> Optional[str]:
        """Add word to buffer and return complete sentence if formed"""
        if not word.strip():
            return None
            
        self.words.append(word.strip())
        
        # Maintain buffer size
        if len(self.words) > self.max_buffer_size:
            self.words.popleft()
        
        # Check if sentence is complete
        if any(word.endswith(ending) for ending in self.sentence_endings):
            sentence = " ".join(self.words)
            self.words.clear()
            return sentence
        
        return None
    
    def get_current_text(self) -> str:
        """Get current accumulated text"""
        return " ".join(self.words)
    
    def clear(self):
        """Clear the buffer"""
        self.words.clear()

class CharacterStabilizer:
    """Stabilizes character predictions to reduce noise"""
    
    def __init__(self, stability_frames: int = 8, confidence_threshold: float = 0.6):
        self.stability_frames = stability_frames
        self.confidence_threshold = confidence_threshold
        self.recent_predictions = deque(maxlen=stability_frames)
        self.last_stable_char = None
        self.same_char_count = 0
        
    def add_prediction(self, char: str) -> Optional[str]:
        """Add a prediction and return stable character if confirmed"""
        self.recent_predictions.append(char)
        
        if len(self.recent_predictions) < self.stability_frames:
            return None
        
        # Count occurrences of each character
        char_counts = Counter(self.recent_predictions)
        most_common_char, count = char_counts.most_common(1)[0]
        
        # Check if character is stable enough
        confidence = count / len(self.recent_predictions)
        
        if confidence >= self.confidence_threshold:
            if most_common_char != self.last_stable_char:
                self.last_stable_char = most_common_char
                self.same_char_count = 0
                return most_common_char
            else:
                self.same_char_count += 1
                # Prevent repeated characters unless it's a special command
                if most_common_char in ['delete', 'space'] or self.same_char_count > 15:
                    self.same_char_count = 0
                    return most_common_char
        
        return None

class GoogleTTSManager:
    """Google TTS manager using gTTS for highest quality speech"""
    
    def __init__(self):
        self.state = TTSState.IDLE
        self.speech_queue = queue.Queue()
        self.is_running = True
        self.system = platform.system().lower()
        
        # Initialize pygame mixer for audio playback
        self._init_pygame()
        
        # Start TTS worker thread
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()
        
        print("🌟 Google TTS initialized - Premium quality speech!")
    
    def _init_pygame(self):
        """Initialize pygame mixer for audio playback"""
        try:
            pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
            pygame.mixer.init()
            print("🎵 Audio system initialized")
        except Exception as e:
            print(f"⚠️ Audio system error: {e}")
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for better Google TTS"""
        processed = text.lower()
        
        # Fix common single letter issues
        replacements = {
            r'\bi\b': 'I',
            r'\bu\b': 'you',  
            r'\br\b': 'are',
            r'\bur\b': 'your',
            r'\bc\b': 'see',
            r'\by\b': 'why',
            r'\bn\b': 'and',
            r'\bk\b': 'okay',
        }
        
        for pattern, replacement in replacements.items():
            processed = re.sub(pattern, replacement, processed)
        
        # Clean up text for Google TTS
        processed = re.sub(r'\s+', ' ', processed).strip()
        
        # Limit length for gTTS (200 char limit)
        if len(processed) > 190:
            processed = processed[:190] + "..."
        
        return processed
    
    def _tts_worker(self):
        """Worker thread for handling Google TTS requests"""
        while self.is_running:
            try:
                text = self.speech_queue.get(timeout=1)
                if text:
                    self.state = TTSState.SPEAKING
                    processed_text = self._preprocess_text(text)
                    print(f"🌟 Google TTS Speaking: {text}")
                    print(f"📝 Processed: {processed_text}")
                    
                    success = self._speak_google_tts(processed_text)
                    if not success:
                        print("📢 Google TTS failed, using system fallback")
                        self._speak_system_fallback(processed_text)
                    
                    self.state = TTSState.IDLE
                    print("✅ Google TTS completed")
                
                self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Google TTS Worker Error: {e}")
                self.state = TTSState.IDLE
    
    def _speak_google_tts(self, text: str) -> bool:
        """Use Google TTS to generate and play speech"""
        temp_file = None
        try:
            print("🌐 >>> USING GOOGLE TTS - Connecting to Google servers...")
            
            # Create gTTS object
            tts = gTTS(text=text, lang='en', slow=False, tld='com')
            
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
            temp_file.close()
            
            print("📥 >>> GOOGLE TTS - Downloading neural voice audio...")
            # Save to temporary file
            tts.save(temp_file.name)
            
            print("🔊 >>> GOOGLE TTS - Playing premium quality audio...")
            # Load and play with pygame
            pygame.mixer.music.load(temp_file.name)
            pygame.mixer.music.play()
            
            # Wait for playback to complete
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            
            print("✅ >>> GOOGLE TTS - Premium neural voice completed!")
            return True
            
        except Exception as e:
            print(f"❌ >>> GOOGLE TTS FAILED: {e}")
            if "Connection" in str(e) or "Network" in str(e):
                print("🌐 >>> Check your internet connection for Google TTS")
            elif "quota" in str(e).lower() or "limit" in str(e).lower():
                print("📊 >>> Google TTS quota exceeded for today")
            elif "tts" in str(e).lower():
                print("🔧 >>> Google TTS service error")
            return False
        finally:
            # Cleanup temporary file
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                    print("🧹 >>> Cleaned up Google TTS audio file")
                except:
                    pass
    
    def _speak_system_fallback(self, text: str):
        """Fallback to system TTS when Google TTS fails"""
        print("⚠️ >>> FALLBACK TO SYSTEM TTS (Google TTS failed)")
        try:
            if self.system == "windows":
                escaped_text = text.replace('"', '""')
                subprocess.run([
                    "powershell", "-WindowStyle", "Hidden", "-Command", 
                    f'Add-Type -AssemblyName System.Speech; ' +
                    f'$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; ' +
                    f'$synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female); ' +
                    f'$synth.Rate = 0; $synth.Volume = 90; $synth.Speak("{escaped_text}")'
                ], creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
            
            elif self.system == "darwin":  # macOS
                subprocess.run(["say", "-v", "Samantha", "-r", "160", text], timeout=30)
            
            elif self.system == "linux":
                subprocess.run([
                    "espeak", "-s", "150", "-a", "200", "-g", "10", text
                ], timeout=30)
            
        except Exception as e:
            print(f"❌ System TTS Fallback Error: {e}")
    
    def speak(self, text: str):
        """Add text to Google TTS speech queue"""
        if text.strip():
            # Clear old items if queue is getting full
            while self.speech_queue.qsize() > 1:
                try:
                    old_item = self.speech_queue.get_nowait()
                    self.speech_queue.task_done()
                    print(f"🧹 Removed old speech: '{old_item}'")
                except queue.Empty:
                    break
            
            self.speech_queue.put(text)
            print(f"🌟 Queued for Google TTS: '{text}'")
    
    def stop(self):
        """Stop Google TTS engine"""
        print("🛑 Stopping Google TTS engine...")
        self.is_running = False
        
        # Stop any playing audio
        try:
            pygame.mixer.music.stop()
        except:
            pass
        
        # Clear the queue
        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
                self.speech_queue.task_done()
            except queue.Empty:
                break
        
        # Wait for thread to finish
        if hasattr(self, 'tts_thread') and self.tts_thread.is_alive():
            self.tts_thread.join(timeout=3)
        
        print("✅ Google TTS engine stopped")
    
    def is_speaking(self) -> bool:
        """Check if currently speaking"""
        return self.state == TTSState.SPEAKING
    """Enhanced TTS manager using pyttsx3 with fresh engine instances"""
    
    def __init__(self):
        self.state = TTSState.IDLE
        self.speech_queue = queue.Queue()
        self.is_running = True
        self.system = platform.system().lower()
        self.use_pyttsx3 = PYTTSX3_AVAILABLE
        self.voice_settings = None
        
        # Test and store voice settings
        self._test_and_store_settings()
        
        # Start TTS worker thread
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()
        
        print(f"🔊 Enhanced TTS initialized for {self.system}")
        if self.use_pyttsx3:
            print("✅ Using fresh pyttsx3 engines for each speech")
        else:
            print("📢 Using system TTS")
    
    def _test_and_store_settings(self):
        """Test pyttsx3 and store optimal voice settings"""
        if not self.use_pyttsx3:
            return
        
        try:
            # Create a test engine to get voice settings
            test_engine = pyttsx3.init()
            
            # Get available voices
            voices = test_engine.getProperty('voices')
            rate = test_engine.getProperty('rate')
            
            # Store optimal settings
            self.voice_settings = {
                'rate': max(150, rate - 50),
                'volume': 0.9,
                'voice_id': None
            }
            
            # Choose best voice
            if voices:
                female_voice = None
                best_voice = voices[0]
                
                for voice in voices:
                    voice_name = voice.name.lower()
                    if any(name in voice_name for name in ['zira', 'hazel', 'samantha', 'female', 'woman']):
                        female_voice = voice
                        break
                    elif any(name in voice_name for name in ['david', 'mark', 'premium']):
                        best_voice = voice
                
                selected_voice = female_voice if female_voice else best_voice
                self.voice_settings['voice_id'] = selected_voice.id
                print(f"🎤 Voice selected: {selected_voice.name}")
            
            # Clean up test engine
            test_engine.stop()
            del test_engine
            print("✅ Voice settings stored successfully")
            
        except Exception as e:
            print(f"⚠️ pyttsx3 test failed: {e} - Using system TTS")
            self.use_pyttsx3 = False
    
    def _create_fresh_engine(self):
        """Create a fresh pyttsx3 engine with stored settings"""
        try:
            engine = pyttsx3.init()
            
            if self.voice_settings:
                engine.setProperty('rate', self.voice_settings['rate'])
                engine.setProperty('volume', self.voice_settings['volume'])
                if self.voice_settings['voice_id']:
                    engine.setProperty('voice', self.voice_settings['voice_id'])
            
            return engine
        except Exception as e:
            print(f"Fresh engine creation failed: {e}")
            return None
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for better pronunciation"""
        processed = text.lower()
        
        # Fix common single letter issues
        replacements = {
            r'\bi\b': 'I',
            r'\bu\b': 'you',  
            r'\br\b': 'are',
            r'\bur\b': 'your',
            r'\bc\b': 'see',
            r'\by\b': 'why',
            r'\bn\b': 'and',
            r'\bk\b': 'okay',
        }
        
        for pattern, replacement in replacements.items():
            processed = re.sub(pattern, replacement, processed)
        
        # Add pauses for natural speech
        processed = re.sub(r'([.!?;])', r'\1 ', processed)
        processed = re.sub(r'\s+', ' ', processed).strip()
        
        return processed
    
    def _tts_worker(self):
        """Worker thread for handling TTS requests"""
        while self.is_running:
            try:
                text = self.speech_queue.get(timeout=1)
                if text:
                    self.state = TTSState.SPEAKING
                    processed_text = self._preprocess_text(text)
                    print(f"🔊 Speaking: {text}")
                    print(f"📝 Processed: {processed_text}")
                    
                    success = False
                    if self.use_pyttsx3:
                        success = self._speak_with_fresh_engine(processed_text)
                    
                    if not success:
                        print("📢 Using system TTS fallback")
                        self._speak_system(processed_text)
                    
                    self.state = TTSState.IDLE
                    print("✅ Speech completed")
                
                self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"TTS Worker Error: {e}")
                self.state = TTSState.IDLE
    
    def _speak_with_fresh_engine(self, text: str) -> bool:
        """Create fresh engine and speak text"""
        engine = None
        try:
            print("🔧 Creating fresh pyttsx3 engine...")
            engine = self._create_fresh_engine()
            
            if engine:
                print("✅ Fresh engine created, speaking...")
                engine.say(text)
                engine.runAndWait()
                print("✅ pyttsx3 speech completed")
                return True
            else:
                print("❌ Failed to create fresh engine")
                return False
                
        except Exception as e:
            print(f"❌ Fresh engine speech failed: {e}")
            return False
        finally:
            # Always cleanup the engine
            if engine:
                try:
                    engine.stop()
                    del engine
                    print("🧹 Fresh engine cleaned up")
                except Exception as cleanup_error:
                    print(f"⚠️ Engine cleanup warning: {cleanup_error}")
                    pass
    
    def _speak_system(self, text: str):
        """Use system TTS to speak text (fallback)"""
        try:
            if self.system == "windows":
                # Enhanced Windows TTS with better parameters
                escaped_text = text.replace('"', '""')
                subprocess.run([
                    "powershell", "-WindowStyle", "Hidden", "-Command", 
                    f'Add-Type -AssemblyName System.Speech; ' +
                    f'$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; ' +
                    f'$synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female); ' +
                    f'$synth.Rate = 0; $synth.Volume = 90; $synth.Speak("{escaped_text}")'
                ], creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
            
            elif self.system == "darwin":  # macOS
                # Use better voice and rate for macOS
                subprocess.run(["say", "-v", "Samantha", "-r", "160", text], timeout=30)
            
            elif self.system == "linux":
                # Enhanced espeak parameters
                subprocess.run([
                    "espeak", "-s", "150", "-a", "200", "-g", "10", text
                ], timeout=30)
            
        except subprocess.TimeoutExpired:
            print("TTS timeout - speech interrupted")
        except Exception as e:
            print(f"System TTS Error: {e}")
    
    def speak(self, text: str):
        """Add text to speech queue"""
        if text.strip():
            # Clear old items if queue is getting full
            while self.speech_queue.qsize() > 1:
                try:
                    old_item = self.speech_queue.get_nowait()
                    self.speech_queue.task_done()
                    print(f"🧹 Removed old speech: '{old_item}'")
                except queue.Empty:
                    break
            
            self.speech_queue.put(text)
            print(f"📋 Queued for speech: '{text}'")
    
    def stop(self):
        """Stop TTS engine"""
        print("🛑 Stopping TTS engine...")
        self.is_running = False
        
        # Clear the queue
        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
                self.speech_queue.task_done()
            except queue.Empty:
                break
        
        # Wait for thread to finish
        if hasattr(self, 'tts_thread') and self.tts_thread.is_alive():
            self.tts_thread.join(timeout=3)
        
        print("✅ TTS engine stopped")
    
    def is_speaking(self) -> bool:
        """Check if currently speaking"""
        return self.state == TTSState.SPEAKING

# Keep the original SimpleTTSManager as fallback
class SimpleTTSManager:
    """Simple TTS manager using system commands (fallback)"""
    
    def __init__(self):
        self.state = TTSState.IDLE
        self.speech_queue = queue.Queue()
        self.is_running = True
        self.system = platform.system().lower()
        
        # Start TTS worker thread
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()
        
        print(f"TTS initialized for {self.system}")
    
    def _tts_worker(self):
        """Worker thread for handling TTS requests"""
        while self.is_running:
            try:
                text = self.speech_queue.get(timeout=1)
                if text:
                    self.state = TTSState.SPEAKING
                    print(f"🔊 Speaking: {text}")
                    self._speak_system(text)
                    self.state = TTSState.IDLE
                self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"TTS Error: {e}")
                self.state = TTSState.IDLE
    
    def _speak_system(self, text: str):
        """Use system TTS to speak text"""
        try:
            if self.system == "windows":
                # Use PowerShell for Windows TTS
                escaped_text = text.replace('"', '""')
                subprocess.Popen([
                    "powershell", "-WindowStyle", "Hidden", "-Command", 
                    f'Add-Type -AssemblyName System.Speech; ' +
                    f'$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; ' +
                    f'$synth.Rate = 2; $synth.Speak("{escaped_text}")'
                ], creationflags=subprocess.CREATE_NO_WINDOW)
            
            elif self.system == "darwin":  # macOS
                subprocess.Popen(["say", text])
            
            elif self.system == "linux":
                subprocess.Popen(["espeak", text])
            
        except Exception as e:
            print(f"TTS Error: {e}")
    
    def speak(self, text: str):
        """Add text to speech queue"""
        if text.strip():
            self.speech_queue.put(text)
    
    def stop(self):
        """Stop TTS engine"""
        self.is_running = False
    
    def is_speaking(self) -> bool:
        """Check if currently speaking"""
        return self.state == TTSState.SPEAKING

class ASLWordFormationApp:
    """Main application class using OpenCV interface"""
    
    def __init__(self):
        print("Initializing ASL Word Formation System...")
        
        # Load trained model
        try:
            model_dict = pickle.load(open('./model.p', 'rb'))
            self.model = model_dict['model']
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise
        
        # Test camera
        print("Testing camera...")
        test_cap = cv2.VideoCapture(0)
        if not test_cap.isOpened():
            print("❌ Camera not available - trying camera index 1")
            test_cap = cv2.VideoCapture(1)
            if not test_cap.isOpened():
                print("❌ No camera found")
                raise Exception("No camera available")
        test_cap.release()
        print("✅ Camera test successful")
        
        # OpenCV and MediaPipe setup
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Label dictionary
        self.labels_dict = {
            0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
            10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S', 19: 'T',
            20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: 'delete', 27: 'nothing', 28: 'space'
        }
        
        # Initialize components
        self.char_stabilizer = CharacterStabilizer(stability_frames=10, confidence_threshold=0.7)
        self.word_buffer = WordBuffer()
        
        # Choose TTS Manager based on availability
        print("🔧 Initializing TTS Manager...")
        print(f"🔍 GTTS_AVAILABLE: {GTTS_AVAILABLE}")
        print(f"🔍 PYTTSX3_AVAILABLE: {PYTTSX3_AVAILABLE}")
        
        if GTTS_AVAILABLE:
            try:
                print("🌟 Attempting to initialize Google TTS...")
                self.tts_manager = GoogleTTSManager()
                self.tts_type = "Google TTS"
                print("✅ Google TTS initialized successfully!")
            except Exception as e:
                print(f"❌ Google TTS initialization failed: {e}")
                print("🔧 Falling back to Enhanced TTS...")
                if PYTTSX3_AVAILABLE:
                    self.tts_manager = EnhancedTTSManager()
                    self.tts_type = "Enhanced TTS"
                else:
                    self.tts_manager = SimpleTTSManager()
                    self.tts_type = "System TTS"
        elif PYTTSX3_AVAILABLE:
            print("🔧 Using Enhanced TTS (pyttsx3)")
            self.tts_manager = EnhancedTTSManager()
            self.tts_type = "Enhanced TTS"
        else:
            print("📢 Using Basic System TTS")
            self.tts_manager = SimpleTTSManager()
            self.tts_type = "System TTS"
        
        print(f"🎯 Final TTS Engine: {self.tts_type}")
        
        # Give TTS a moment to initialize
        time.sleep(0.5)
        
        # Text management
        self.current_word = ""
        self.completed_text = ""
        self.last_action_time = time.time()
        self.word_completion_delay = 2.5  # Seconds to wait before considering word complete
        
        # Display management
        self.last_display_update = time.time()
        self.display_update_interval = 0.1  # Update display every 100ms
        
        print("✅ System initialized successfully!")
        print("\n📋 CONTROLS:")
        print("• Sign letters to form words")
        print("• Words auto-complete after 2.5 seconds")
        print("• Use 'space' gesture to manually complete words")
        print("• Use 'delete' gesture to remove characters")
        print("• Sentences ending with . ! ? ; are automatically spoken")
        print("• Press 'q' to quit")
        print("• Press 'c' to clear current word")
        print("• Press 'x' to clear all text")
        print("• Press 's' to speak current text")
        print("• Press 't' to test TTS")
        print(f"\n🎯 TTS ENGINE: {self.tts_type}")
        if GTTS_AVAILABLE:
            print("🌟 Google TTS Active - Premium neural voice quality!")
            print("🌐 Requires internet connection")
            print("📊 Free tier: ~50-100 requests/day")
        elif PYTTSX3_AVAILABLE:
            print("✅ Enhanced TTS (pyttsx3) is active!")
        else:
            print("⚠️ Install Google TTS for best quality: pip install gtts pygame")
        print("\n🎯 Start signing to begin!\n")
    
    def run(self):
        """Main application loop"""
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                # Process frame
                self.process_frame(frame)
                
                # Check for word completion timeout
                self.check_word_completion_timeout()
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quitting...")
                    break
                elif key == ord('c'):
                    self.clear_current_word()
                elif key == ord('x'):
                    self.clear_all_text()
                elif key == ord('s'):
                    self.speak_current_text()
                elif key == ord('t'):
                    self.test_tts()
                elif key == ord(' '):
                    if self.current_word:
                        self.complete_current_word()
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Runtime error: {e}")
        finally:
            self.cleanup()
    
    def process_frame(self, frame):
        """Process a single frame for hand detection and character prediction"""
        data_aux = []
        x_ = []
        y_ = []
        
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        predicted_character = None
        
        if results.multi_hand_landmarks:
            # Process only the first detected hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
            
            # Extract normalized coordinates
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                x_.append(x)
                y_.append(y)
            
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))
            
            # Predict if feature vector is correct size
            if len(data_aux) == 42:
                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10
                x2 = int(max(x_) * W) + 10
                y2 = int(max(y_) * H) + 10
                
                prediction = self.model.predict([np.asarray(data_aux)])
                predicted_character = self.labels_dict[int(prediction[0])]
                
                # Draw bounding box and prediction
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
                cv2.putText(frame, predicted_character, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)
        
        # Process stable character
        if predicted_character:
            stable_char = self.char_stabilizer.add_prediction(predicted_character)
            if stable_char:
                self.handle_character_input(stable_char)
        
        # Add overlay information
        self.add_overlay_info(frame)
        
        # Display frame
        cv2.imshow('ASL Word Formation System', frame)
    
    def add_overlay_info(self, frame):
        """Add text overlay to the frame"""
        H, W = frame.shape[:2]
        
        # Background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (W-10, 140), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Current word
        current_word_display = self.current_word if self.current_word else "[forming word...]"
        cv2.putText(frame, f"Current Word: {current_word_display}", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Completed text (last 40 characters)
        display_text = self.completed_text[-40:] if len(self.completed_text) > 40 else self.completed_text
        cv2.putText(frame, f"Text: {display_text}", (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Status
        status = "Ready" if not self.tts_manager.is_speaking() else "Speaking..."
        cv2.putText(frame, f"Status: {status} ({self.tts_type})", (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # TTS Quality indicator
        if hasattr(self, 'tts_type'):
            if self.tts_type == "Google TTS":
                quality_color = (0, 255, 0)
                quality_text = "🌟 Google TTS - Premium Quality"
            elif self.tts_type == "Enhanced TTS":
                quality_color = (0, 255, 255)
                quality_text = "Enhanced TTS (pyttsx3)"
            else:
                quality_color = (0, 165, 255)
                quality_text = "System TTS (upgrade available)"
        else:
            quality_color = (200, 200, 200)
            quality_text = "TTS Initializing..."
            
        cv2.putText(frame, quality_text, (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, quality_color, 1)
        
        # Controls
        cv2.putText(frame, "q:quit c:clear word x:clear all s:speak", (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    def handle_character_input(self, character: str):
        """Handle a stable character input"""
        current_time = time.time()
        self.last_action_time = current_time
        
        if character == 'delete':
            self.delete_character()
        elif character == 'space':
            self.add_space()
        elif character == 'nothing':
            # Ignore 'nothing' predictions
            pass
        else:
            # Add regular character
            self.add_character(character)
        
        # Print to console for debugging
        if character != 'nothing':
            print(f"📝 Action: {character} | Word: '{self.current_word}' | Text: '{self.completed_text[-20:]}'")
    
    def add_character(self, char: str):
        """Add a character to the current word"""
        self.current_word += char.lower()
        print(f"➕ Added '{char}' -> Current word: '{self.current_word}'")
    
    def delete_character(self):
        """Delete the last character"""
        if self.current_word:
            deleted_char = self.current_word[-1]
            self.current_word = self.current_word[:-1]
            print(f"🗑️ Deleted '{deleted_char}' -> Current word: '{self.current_word}'")
        else:
            # Delete from completed text if current word is empty
            if self.completed_text:
                self.completed_text = self.completed_text[:-1]
                print(f"🗑️ Deleted from completed text -> '{self.completed_text[-20:]}'")
    
    def add_space(self):
        """Add a space (complete current word)"""
        if self.current_word.strip():
            self.complete_current_word()
        else:
            # Add space to completed text
            self.completed_text += " "
            print("➕ Added space")
    
    def complete_current_word(self):
        """Complete the current word and add to completed text"""
        if self.current_word.strip():
            word = self.current_word.strip()
            self.completed_text += word + " "
            
            print(f"✅ Completed word: '{word}'")
            
            # Add to word buffer for sentence formation
            complete_sentence = self.word_buffer.add_word(word)
            if complete_sentence:
                print(f"🎯 Complete sentence formed: '{complete_sentence}'")
                self.tts_manager.speak(complete_sentence)
            
            self.current_word = ""
    
    def check_word_completion_timeout(self):
        """Check if current word should be auto-completed due to timeout"""
        if (self.current_word and 
            time.time() - self.last_action_time > self.word_completion_delay):
            print(f"⏰ Auto-completing word after timeout: '{self.current_word}'")
            self.complete_current_word()
    
    def clear_current_word(self):
        """Clear the current word"""
        if self.current_word:
            print(f"🧹 Cleared current word: '{self.current_word}'")
            self.current_word = ""
    
    def clear_all_text(self):
        """Clear all text"""
        print("🧹 Clearing all text")
        self.current_word = ""
        self.completed_text = ""
        self.word_buffer.clear()
    
    def speak_current_text(self):
        """Speak the current completed text"""
        if self.completed_text.strip():
            text_to_speak = self.completed_text.strip()
            print(f"🔊 Speaking current text: '{text_to_speak}'")
            self.tts_manager.speak(text_to_speak)
        else:
            print("❌ No text to speak")
    
    def test_tts(self):
        """Test TTS functionality"""
        test_messages = [
            "Hello, this is Google TTS test one.",
            "Testing premium quality speech.",
            "Google neural voices sound amazing!"
        ]
        
        for i, message in enumerate(test_messages, 1):
            print(f"🧪 TTS Test {i}: '{message}'")
            self.tts_manager.speak(message)
            time.sleep(1)  # Delay between tests for Google TTS
    
    def cleanup(self):
        """Clean up resources"""
        print("🧹 Cleaning up...")
        self.tts_manager.stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")

# Main execution
if __name__ == "__main__":
    try:
        app = ASLWordFormationApp()
        app.run()
    except Exception as e:
        print(f"❌ Application error: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure model.p exists in current directory")
        print("2. Check if camera is available")
        print("3. Make sure OpenCV is properly installed")
        print("4. For Google TTS: pip install gtts pygame")
        print("5. For Enhanced TTS: pip install pyttsx3")
        print("6. Ensure internet connection for Google TTS")
        input("Press Enter to exit...") 