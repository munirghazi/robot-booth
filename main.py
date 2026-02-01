#!/usr/bin/env python3
"""
Interactive Charity Booth Robot - Main Entry Point

A fully integrated booth application that:
1. Detects visitors using face recognition
2. Welcomes them with personalized Arabic greetings
3. Collects name and phone number (with GDPR consent)
4. Recommends charity projects based on interests
5. Stores interactions and supports follow-up

Usage:
    python main.py [options]

Commands:
    (default)           Run the full interactive booth with camera
    --demo              Run text-based demo (no camera/audio)
    --gui               Launch PyQt GUI interface
    --web               Launch Streamlit web interface
    --audio-test        Test audio input/output
    --list-charities    List all charity projects
    --healthcheck       Run system health checks
    --stats             Show booth statistics
    --export-contacts   Export follow-up contacts to CSV

Environment Variables:
    See env.example for all configuration options
"""

import sys
import os
import argparse
import signal
import time
import threading
from typing import Optional, Callable
from dataclasses import dataclass

# Setup encoding early
def setup_encoding():
    """Configure stdout/stderr for Unicode support."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

setup_encoding()

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Import configuration
from config import CONFIG


# ===========================================
# Application Components
# ===========================================

@dataclass
class BoothComponents:
    """Container for all booth components."""
    audio_handler: Optional[object] = None
    conversation_manager: Optional[object] = None
    charity_recommender: Optional[object] = None
    data_manager: Optional[object] = None
    face_data_manager: Optional[object] = None
    
    @property
    def is_initialized(self) -> bool:
        return all([
            self.audio_handler,
            self.conversation_manager,
            self.charity_recommender,
            self.data_manager
        ])


class BoothApplication:
    """
    Main booth application controller.
    Integrates all modules and manages the conversation loop.
    """
    
    def __init__(self, use_camera: bool = True, use_audio: bool = True, use_llm: bool = True):
        self.use_camera = use_camera
        self.use_audio = use_audio
        self.use_llm = use_llm
        
        self.components = BoothComponents()
        self._running = False
        self._shutdown_event = threading.Event()
        
        # Camera-related
        self._camera = None
        self._current_frame = None
        self._face_encoding = None
        self._detected_gender = None
    
    def initialize(self) -> bool:
        """Initialize all components."""
        print("\n" + "=" * 60)
        print("🚀 Initializing Charity Booth Robot...")
        print("=" * 60)
        
        try:
            # 1. Initialize Audio Handler
            print("\n[1/5] Initializing Audio Handler...")
            if self.use_audio:
                from audio_handler import AudioHandler
                self.components.audio_handler = AudioHandler()
                print(f"      ✓ STT Provider: {self.components.audio_handler.stt_provider.name}")
                print(f"      ✓ TTS Provider: {self.components.audio_handler.tts_provider.name}")
            else:
                # Create mock audio handler for text mode
                self.components.audio_handler = MockAudioHandler()
                print("      ✓ Using text-based input/output (no audio)")
            
            # 2. Initialize Charity Recommender
            print("\n[2/5] Initializing Charity Recommender...")
            from charity_recommender import CHARITY_RECOMMENDER
            self.components.charity_recommender = CHARITY_RECOMMENDER
            project_count = len(CHARITY_RECOMMENDER.get_all_projects())
            print(f"      ✓ Loaded {project_count} charity projects")
            
            # 3. Initialize Data Manager
            print("\n[3/5] Initializing Data Manager...")
            from data_manager import DATABASE, FaceDataManager, ENCRYPTION
            self.components.data_manager = DATABASE
            self.components.face_data_manager = FaceDataManager()
            
            stats = DATABASE.get_statistics()
            print(f"      ✓ Database: {stats['total_visitors']} visitors, {stats['total_interactions']} interactions")
            print(f"      ✓ Encryption: {'Enabled' if ENCRYPTION.is_available else 'Disabled'}")
            
            # 4. Initialize Conversation Manager
            print("\n[4/5] Initializing Conversation Manager...")
            from conversation_manager import ConversationManager, ConversationState
            
            self.components.conversation_manager = ConversationManager(
                speak_func=self._speak,
                listen_func=self._listen,
                listen_yes_no_func=self._listen_yes_no,
                use_llm=self.use_llm
            )
            
            # Set callbacks
            self.components.conversation_manager.on_state_change = self._on_state_change
            self.components.conversation_manager.on_error = self._on_error
            
            print(f"      ✓ LLM: {'Enabled' if self.use_llm else 'Disabled'}")
            
            # 5. Initialize Camera (if enabled)
            print("\n[5/5] Initializing Camera...")
            if self.use_camera:
                try:
                    import cv2
                    self._camera = cv2.VideoCapture(CONFIG.camera.index)
                    if self._camera.isOpened():
                        self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.camera.frame_width)
                        self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.camera.frame_height)
                        print(f"      ✓ Camera {CONFIG.camera.index} opened")
                    else:
                        print("      ⚠ Camera not available - face detection disabled")
                        self._camera = None
                except ImportError:
                    print("      ⚠ OpenCV not installed - camera disabled")
                    self._camera = None
            else:
                print("      ⚠ Camera disabled by configuration")
            
            print("\n" + "=" * 60)
            print("✅ All components initialized successfully!")
            print("=" * 60 + "\n")
            
            return True
            
        except Exception as e:
            print(f"\n❌ Initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _speak(self, text: str) -> None:
        """Speak text using TTS."""
        print(f"🤖 Robot: {text}")
        
        if self.components.audio_handler and self.use_audio:
            try:
                self.components.audio_handler.speak(text)
            except Exception as e:
                print(f"   [TTS Error: {e}]")
    
    def _listen(self, timeout_sec: int = None, phrase_limit: float = None, lang: str = None) -> Optional[str]:
        """Listen for user speech."""
        timeout_sec = timeout_sec or CONFIG.conversation.listen_timeout
        
        if self.components.audio_handler and self.use_audio:
            try:
                print("🎤 Listening...")
                text = self.components.audio_handler.listen(
                    timeout_sec=timeout_sec,
                    phrase_limit_sec=phrase_limit,
                    language=lang or CONFIG.audio.default_language
                )
                if text:
                    print(f"👤 User: {text}")
                return text
            except Exception as e:
                print(f"   [STT Error: {e}]")
                return None
        else:
            # Text input fallback
            try:
                text = input("👤 You: ").strip()
                return text if text else None
            except (EOFError, KeyboardInterrupt):
                return None
    
    def _listen_yes_no(self, timeout_sec: int = 8, phrase_limit: float = 2.5) -> Optional[bool]:
        """Listen for yes/no response."""
        if self.components.audio_handler and self.use_audio:
            try:
                print("🎤 Listening (yes/no)...")
                result = self.components.audio_handler.listen_yes_no(
                    timeout_sec=timeout_sec,
                    phrase_limit_sec=phrase_limit
                )
                if result is not None:
                    print(f"👤 User: {'Yes' if result else 'No'}")
                return result
            except Exception as e:
                print(f"   [STT Error: {e}]")
                return None
        else:
            # Text input fallback
            try:
                text = input("👤 You (yes/no): ").strip().lower()
                if text in ("yes", "y", "نعم", "اي", "ايوه", "1"):
                    return True
                elif text in ("no", "n", "لا", "لأ", "0"):
                    return False
                return None
            except (EOFError, KeyboardInterrupt):
                return None
    
    def _on_state_change(self, new_state) -> None:
        """Handle conversation state change."""
        from conversation_manager import ConversationState
        
        # Update GUI if available
        state_names = {
            ConversationState.IDLE: "Idle",
            ConversationState.WELCOME: "Welcome",
            ConversationState.ASK_NAME: "Asking Name",
            ConversationState.ASK_PHONE: "Asking Phone",
            ConversationState.ASK_INTERESTS: "Asking Interests",
            ConversationState.SHOW_RECOMMENDATIONS: "Showing Recommendations",
            ConversationState.GOODBYE: "Goodbye",
        }
        print(f"📍 State: {state_names.get(new_state, new_state.name)}")
    
    def _on_error(self, error_msg: str) -> None:
        """Handle conversation error."""
        print(f"⚠️ Error: {error_msg}")
    
    def _detect_face(self) -> bool:
        """Detect face from camera and check if returning visitor."""
        if not self._camera:
            return False
        
        try:
            import cv2
            import face_recognition
            
            ret, frame = self._camera.read()
            if not ret:
                return False
            
            self._current_frame = frame
            
            # Convert to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            face_locations = face_recognition.face_locations(rgb_frame)
            if not face_locations:
                return False
            
            # Get encoding for first face
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            if not face_encodings:
                return False
            
            self._face_encoding = face_encodings[0]
            
            # Check if returning visitor
            if self.components.data_manager:
                visitor = self.components.data_manager.get_visitor_by_face(
                    self._face_encoding.tolist(),
                    tolerance=CONFIG.camera.face_tolerance
                )
                if visitor:
                    print(f"👋 Recognized: {visitor.name}")
                    self.components.conversation_manager.set_returning_visitor(
                        visitor.name, visitor.phone
                    )
                    self.components.data_manager.update_visitor_visit(visitor.id)
                    return True
            
            # Try to detect gender (basic heuristic or model)
            self._detected_gender = None  # Could integrate gender detection model
            
            return True
            
        except Exception as e:
            print(f"Face detection error: {e}")
            return False
    
    def _wait_for_face(self, timeout_sec: int = 30) -> bool:
        """Wait for a face to appear in camera view."""
        if not self._camera:
            return True  # Skip face detection if no camera
        
        print("👁️ Waiting for visitor...")
        start_time = time.time()
        
        while time.time() - start_time < timeout_sec:
            if self._shutdown_event.is_set():
                return False
            
            if self._detect_face():
                return True
            
            time.sleep(0.1)
        
        return False
    
    def _save_interaction(self) -> None:
        """Save the completed interaction to database."""
        if not self.components.data_manager:
            return
        
        try:
            from data_manager import Visitor, Interaction, ConsentType, ConsentStatus
            
            cm = self.components.conversation_manager
            session = cm.session
            
            # Save or update visitor
            if session.consent_given and session.name:
                visitor = Visitor(
                    name=session.name,
                    phone=session.phone,
                    gender=session.gender,
                    consent_status=ConsentStatus.GRANTED.value,
                    interests=[session.interests] if session.interests else [],
                    face_encoding=session.face_encoding.tolist() if session.face_encoding is not None else None
                )
                
                visitor_id = self.components.data_manager.save_visitor(visitor)
                
                # Log consent
                self.components.data_manager.log_consent(
                    visitor_id,
                    ConsentType.DATA_COLLECTION,
                    ConsentStatus.GRANTED,
                    method="voice"
                )
                
                # Save interaction
                interaction = Interaction(
                    visitor_id=visitor_id,
                    session_id=str(int(session.start_time * 1000)),
                    duration_sec=session.duration_sec,
                    consent_given=True,
                    interests_expressed=session.interests,
                    projects_shown=[str(p.id) for p in session.recommended_projects] if session.recommended_projects else [],
                    project_selected=str(session.selected_project.id) if session.selected_project else None,
                    donation_interest=session.wants_to_donate
                )
                
                self.components.data_manager.log_interaction(interaction)
                print(f"💾 Interaction saved (Visitor ID: {visitor_id})")
                
        except Exception as e:
            print(f"Error saving interaction: {e}")
    
    def run_conversation(self) -> None:
        """Run a single conversation cycle."""
        from conversation_manager import ConversationState
        
        cm = self.components.conversation_manager
        cm.reset()
        
        try:
            # Wait for face (if camera enabled)
            if self.use_camera and not self._wait_for_face():
                return
            
            # Set face data if available
            if self._face_encoding is not None:
                cm.set_face_data(self._face_encoding, self._detected_gender)
            
            # Run the complete conversation flow
            # The ConversationManager handles all state transitions automatically
            session = cm.run()
            
            # Mark consent as given if conversation completed successfully
            if session.name:
                session.consent_given = True
            
            # Save interaction to database
            self._save_interaction()
            
        except KeyboardInterrupt:
            print("\n⚠️ Conversation interrupted")
        except Exception as e:
            print(f"❌ Conversation error: {e}")
            import traceback
            traceback.print_exc()
    
    def run_main_loop(self) -> None:
        """Run the main event loop."""
        print("\n" + "=" * 60)
        print("🎁 Charity Booth Robot - Ready!")
        print("=" * 60)
        print("\nControls:")
        print("  - Press Ctrl+C to stop")
        print("  - Robot will wait for visitors")
        print("\n" + "-" * 60 + "\n")
        
        self._running = True
        
        # Setup signal handler for graceful shutdown
        def signal_handler(sig, frame):
            print("\n\n⚠️ Shutdown requested...")
            self._running = False
            self._shutdown_event.set()
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        try:
            while self._running:
                # Run single conversation
                self.run_conversation()
                
                if self._running:
                    print("\n" + "-" * 40)
                    print("🔄 Ready for next visitor...")
                    print("-" * 40 + "\n")
                    
                    # Brief pause between visitors
                    time.sleep(2)
        
        finally:
            self.shutdown()
    
    def shutdown(self) -> None:
        """Clean up resources."""
        print("\n🛑 Shutting down...")
        
        self._running = False
        self._shutdown_event.set()
        
        # Release camera
        if self._camera:
            self._camera.release()
            print("   ✓ Camera released")
        
        # Close database
        if self.components.data_manager:
            try:
                # Apply retention policy before shutdown
                stats = self.components.data_manager.apply_retention_policy()
                if stats['anonymized'] or stats['deleted']:
                    print(f"   ✓ Retention policy applied: {stats}")
            except Exception:
                pass
        
        print("   ✓ Shutdown complete\n")


class MockAudioHandler:
    """Mock audio handler for text-based mode."""
    
    @property
    def stt_provider(self):
        return type('obj', (object,), {'name': 'Text Input'})()
    
    @property
    def tts_provider(self):
        return type('obj', (object,), {'name': 'Text Output'})()
    
    def speak(self, text: str) -> None:
        pass  # Already printed by _speak
    
    def listen(self, timeout_sec: int = None, phrase_limit_sec: float = None, language: str = None) -> Optional[str]:
        return None  # Handled by main _listen
    
    def listen_yes_no(self, timeout_sec: int = 8, phrase_limit_sec: float = 2.5) -> Optional[bool]:
        return None  # Handled by main _listen_yes_no


# ===========================================
# CLI Commands
# ===========================================

def run_healthcheck() -> bool:
    """Run system health checks."""
    print("\n" + "=" * 50)
    print("🔍 Running Health Checks...")
    print("=" * 50)
    
    checks = []
    
    # Core dependencies
    modules = [
        ("OpenCV", "cv2", lambda m: m.__version__),
        ("Face Recognition", "face_recognition", lambda m: "OK"),
        ("SoundDevice", "sounddevice", lambda m: m.__version__),
        ("Edge TTS", "edge_tts", lambda m: "OK"),
        ("Pygame", "pygame", lambda m: m.version.ver),
        ("NumPy", "numpy", lambda m: m.__version__),
        ("PyQt6", "PyQt6", lambda m: "OK"),
    ]
    
    for name, module, version_func in modules:
        try:
            m = __import__(module)
            checks.append((name, True, version_func(m)))
        except ImportError as e:
            checks.append((name, False, "Not installed"))
    
    # Check hardware
    print("\n📦 Dependencies:")
    for name, passed, info in checks:
        status = "✓" if passed else "✗"
        print(f"  {status} {name}: {info}")
    
    # Camera check
    print("\n🎥 Camera:")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                print(f"  ✓ Camera available ({w}x{h})")
            else:
                print("  ✗ Camera opened but can't read frames")
            cap.release()
        else:
            print("  ✗ Camera not available")
    except Exception as e:
        print(f"  ✗ Camera error: {e}")
    
    # Microphone check
    print("\n🎤 Microphone:")
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        inputs = [d for d in devices if d['max_input_channels'] > 0]
        if inputs:
            default = sd.query_devices(kind='input')
            print(f"  ✓ {len(inputs)} input device(s) found")
            print(f"  ✓ Default: {default['name']}")
        else:
            print("  ✗ No input devices found")
    except Exception as e:
        print(f"  ✗ Audio error: {e}")
    
    # API keys
    print("\n🔑 API Keys:")
    api_keys = [
        ("OpenAI", "OPENAI_API_KEY"),
        ("Anthropic", "ANTHROPIC_API_KEY"),
        ("ElevenLabs", "ELEVENLABS_API_KEY"),
        ("AssemblyAI", "ASSEMBLYAI_API_KEY"),
    ]
    for name, env_var in api_keys:
        value = os.getenv(env_var, "")
        if value:
            masked = value[:8] + "..." + value[-4:]
            print(f"  ✓ {name}: {masked}")
        else:
            print(f"  - {name}: Not configured")
    
    # Database
    print("\n💾 Database:")
    try:
        from data_manager import DATABASE
        stats = DATABASE.get_statistics()
        print(f"  ✓ Connected: {stats['total_visitors']} visitors")
    except Exception as e:
        print(f"  ✗ Database error: {e}")
    
    print("\n" + "=" * 50 + "\n")
    return all(passed for _, passed, _ in checks[:3])  # Core deps


def list_charities():
    """List all charity projects."""
    from charity_recommender import CHARITY_RECOMMENDER, Categories, CATEGORY_INFO
    
    print("\n" + "=" * 60)
    print("🎁 CHARITY PROJECTS DATABASE")
    print("=" * 60)
    
    for cat_id in [c.value for c in Categories]:
        cat_info = CATEGORY_INFO.get(cat_id, {})
        projects = CHARITY_RECOMMENDER.get_by_category(cat_id)
        
        if not projects:
            continue
        
        print(f"\n{cat_info.get('icon', '📋')} {cat_info.get('name_ar', cat_id)} ({cat_info.get('name_en', cat_id)})")
        print("-" * 50)
        
        for p in projects:
            progress = f"{int(p.progress_percent)}%"
            print(f"  [{p.id}] {p.name_en}")
            print(f"        {p.name_ar}")
            print(f"        Progress: {progress} | Priority: {p.priority}")
            print()
    
    total = len(CHARITY_RECOMMENDER.get_all_projects(active_only=False))
    active = len(CHARITY_RECOMMENDER.get_all_projects(active_only=True))
    print(f"\n📊 Total: {total} projects ({active} active)")
    print("=" * 60)


def show_stats():
    """Show booth statistics."""
    from data_manager import DATABASE
    
    print("\n" + "=" * 50)
    print("📊 BOOTH STATISTICS")
    print("=" * 50)
    
    stats = DATABASE.get_statistics()
    
    print(f"\n👥 Visitors:")
    print(f"   Total:          {stats['total_visitors']}")
    print(f"   Returning:      {stats['returning_visitors']}")
    print(f"   Anonymized:     {stats['anonymized_visitors']}")
    
    print(f"\n📝 Consent:")
    for status, count in stats.get('consent_breakdown', {}).items():
        print(f"   {status.title()}: {count}")
    
    print(f"\n💬 Interactions:")
    print(f"   Total:          {stats['total_interactions']}")
    print(f"   Avg Duration:   {stats['avg_interaction_duration']}s")
    
    print(f"\n🔒 GDPR:")
    print(f"   Consent Records: {stats['total_consent_records']}")
    print(f"   GDPR Actions:    {stats['total_gdpr_actions']}")
    print(f"   Expiring Soon:   {stats['expiring_soon']}")
    
    print("\n" + "=" * 50)


def run_demo():
    """Run text-based demo without camera/audio."""
    app = BoothApplication(use_camera=False, use_audio=False, use_llm=False)
    
    if app.initialize():
        print("\n" + "=" * 60)
        print("🎮 DEMO MODE (Text-based)")
        print("=" * 60)
        print("Type your responses when prompted.")
        print("Press Ctrl+C to exit.\n")
        
        app.run_conversation()


def run_gui():
    """Launch PyQt GUI interface."""
    try:
        from booth_gui import main as gui_main
        gui_main()
    except ImportError as e:
        print(f"GUI error: {e}")
        print("Make sure PyQt6 is installed: pip install PyQt6")


def run_web():
    """Launch Streamlit web interface."""
    import subprocess
    
    try:
        import streamlit
    except ImportError:
        print("Streamlit not installed. Install with: pip install streamlit")
        return
    
    web_app = os.path.join(os.path.dirname(__file__), "web_app.py")
    
    if not os.path.exists(web_app):
        print("Creating web interface...")
        create_web_app(web_app)
    
    print("Launching web interface...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", web_app])


def create_web_app(path: str):
    """Create the Streamlit web app file."""
    content = '''"""Streamlit Web Interface for Charity Booth Robot"""
import streamlit as st
from charity_recommender import CHARITY_RECOMMENDER, Categories, CATEGORY_INFO
from data_manager import DATABASE

st.set_page_config(page_title="Charity Booth", page_icon="🎁", layout="wide")

st.title("🎁 Interactive Charity Booth")

# Sidebar
with st.sidebar:
    st.header("📊 Statistics")
    stats = DATABASE.get_statistics()
    st.metric("Total Visitors", stats["total_visitors"])
    st.metric("Returning", stats["returning_visitors"])

# Main tabs
tab1, tab2 = st.tabs(["🔍 Find Projects", "📋 All Projects"])

with tab1:
    st.header("Find Charity Projects")
    interest = st.text_input("What interests you?", placeholder="e.g., education, health")
    
    if st.button("Find", type="primary"):
        projects = CHARITY_RECOMMENDER.recommend_by_interest(interest) if interest else CHARITY_RECOMMENDER.get_top_recommendations()
        
        for p in projects:
            with st.container():
                st.subheader(p.name_en)
                st.caption(p.name_ar)
                st.write(p.description_en)
                st.progress(p.progress_percent / 100)
                st.markdown("---")

with tab2:
    for cat in Categories:
        projects = CHARITY_RECOMMENDER.get_by_category(cat.value)
        if projects:
            with st.expander(f"{CATEGORY_INFO[cat.value]['icon']} {cat.value.title()} ({len(projects)})"):
                for p in projects:
                    st.markdown(f"**{p.name_en}** - {p.name_ar}")
'''
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def run_audio_test():
    """Test audio input/output."""
    print("\n" + "=" * 50)
    print("🔊 Audio Test")
    print("=" * 50)
    
    from audio_handler import AudioHandler
    
    handler = AudioHandler()
    
    print(f"\nSTT Provider: {handler.stt_provider.name}")
    print(f"TTS Provider: {handler.tts_provider.name}")
    
    # Test TTS
    print("\n[Testing TTS...]")
    handler.test_tts("مرحباً، هذا اختبار للصوت")
    
    # Test microphone
    print("\n[Testing Microphone...]")
    handler.test_microphone()
    
    # Test STT
    print("\n[Testing STT - Speak now...]")
    handler.test_stt(duration_sec=5)
    
    print("\n" + "=" * 50)


def export_contacts():
    """Export follow-up contacts to CSV."""
    from data_manager import DATABASE
    
    output_path = f"contacts_export_{int(time.time())}.csv"
    DATABASE.export_contacts_csv(output_path, follow_up_only=False)
    print(f"✓ Contacts exported to: {output_path}")


def run_booth():
    """Run the full interactive booth."""
    app = BoothApplication(
        use_camera=True,
        use_audio=True,
        use_llm=CONFIG.conversation.use_llm
    )
    
    if app.initialize():
        app.run_main_loop()


# ===========================================
# Main Entry Point
# ===========================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="🎁 Interactive Charity Booth Robot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument("--demo", action="store_true", help="Run text-based demo (no camera/audio)")
    parser.add_argument("--gui", action="store_true", help="Launch PyQt GUI interface")
    parser.add_argument("--web", action="store_true", help="Launch Streamlit web interface")
    parser.add_argument("--audio-test", action="store_true", help="Test audio input/output")
    parser.add_argument("--list-charities", action="store_true", help="List all charity projects")
    parser.add_argument("--healthcheck", action="store_true", help="Run system health checks")
    parser.add_argument("--stats", action="store_true", help="Show booth statistics")
    parser.add_argument("--export-contacts", action="store_true", help="Export contacts to CSV")
    parser.add_argument("--no-camera", action="store_true", help="Run without camera")
    parser.add_argument("--no-audio", action="store_true", help="Run without audio (text mode)")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM responses")
    parser.add_argument("--version", action="version", version="Charity Booth Robot v2.0")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 50)
    print("    🎁 Interactive Charity Booth Robot v2.0")
    print("=" * 50)
    
    # Route to appropriate command
    if args.healthcheck:
        run_healthcheck()
    elif args.list_charities:
        list_charities()
    elif args.stats:
        show_stats()
    elif args.audio_test:
        run_audio_test()
    elif args.export_contacts:
        export_contacts()
    elif args.demo:
        run_demo()
    elif args.gui:
        run_gui()
    elif args.web:
        run_web()
    else:
        # Run full booth
        if args.no_camera or args.no_audio:
            app = BoothApplication(
                use_camera=not args.no_camera,
                use_audio=not args.no_audio,
                use_llm=not args.no_llm
            )
            if app.initialize():
                app.run_main_loop()
        else:
            run_booth()


if __name__ == "__main__":
    main()
