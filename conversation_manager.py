"""
Conversation management for the Interactive Charity Booth Robot.
Uses OpenAI/Claude API for natural language responses and handles
the conversation flow state machine.
"""
from __future__ import annotations

import os
import time
import json
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional, Any, Dict, List
from abc import ABC, abstractmethod

from config import CONFIG


# ===========================================
# Conversation States
# ===========================================

class ConversationState(Enum):
    """States in the conversation flow."""
    IDLE = auto()                       # Waiting for visitor
    DETECTING_FACE = auto()             # Looking for face
    WELCOME = auto()                    # Initial welcome greeting
    ASK_NAME = auto()                   # Asking for visitor's name
    CONFIRM_NAME = auto()               # Confirming the name
    ASK_PHONE = auto()                  # Asking for phone number
    CONFIRM_PHONE = auto()              # Confirming phone number
    ASK_INTERESTS = auto()              # Asking about charity interests
    SHOW_RECOMMENDATIONS = auto()       # Presenting recommendations
    PROJECT_DETAILS = auto()            # Showing specific project
    ASK_DONATION = auto()               # Asking about donation interest
    GOODBYE = auto()                    # Farewell
    COMPLETED = auto()                  # Conversation finished
    ERROR = auto()                      # Error recovery state


# State transition map
VALID_TRANSITIONS: Dict[ConversationState, List[ConversationState]] = {
    ConversationState.IDLE: [ConversationState.DETECTING_FACE, ConversationState.WELCOME],
    ConversationState.DETECTING_FACE: [ConversationState.WELCOME, ConversationState.ERROR],
    ConversationState.WELCOME: [ConversationState.ASK_NAME, ConversationState.ASK_INTERESTS],
    ConversationState.ASK_NAME: [ConversationState.CONFIRM_NAME, ConversationState.ASK_PHONE, ConversationState.ERROR],
    ConversationState.CONFIRM_NAME: [ConversationState.ASK_PHONE, ConversationState.ASK_NAME],
    ConversationState.ASK_PHONE: [ConversationState.CONFIRM_PHONE, ConversationState.ASK_INTERESTS, ConversationState.ERROR],
    ConversationState.CONFIRM_PHONE: [ConversationState.ASK_INTERESTS, ConversationState.ASK_PHONE],
    ConversationState.ASK_INTERESTS: [ConversationState.SHOW_RECOMMENDATIONS, ConversationState.GOODBYE],
    ConversationState.SHOW_RECOMMENDATIONS: [ConversationState.PROJECT_DETAILS, ConversationState.ASK_DONATION, ConversationState.GOODBYE],
    ConversationState.PROJECT_DETAILS: [ConversationState.ASK_DONATION, ConversationState.SHOW_RECOMMENDATIONS, ConversationState.GOODBYE],
    ConversationState.ASK_DONATION: [ConversationState.GOODBYE],
    ConversationState.GOODBYE: [ConversationState.COMPLETED],
    ConversationState.ERROR: [ConversationState.ASK_NAME, ConversationState.ASK_PHONE, ConversationState.GOODBYE],
    ConversationState.COMPLETED: [],
}


# ===========================================
# Session Data
# ===========================================

@dataclass
class VisitorSession:
    """Holds all visitor data during conversation."""
    # Identity
    face_encoding: Optional[Any] = None
    visitor_id: Optional[int] = None
    is_returning: bool = False
    gender: Optional[str] = None  # "male" | "female" | None
    
    # Collected info
    name: str = ""
    name_confirmed: bool = False
    phone: str = ""
    phone_confirmed: bool = False
    
    # Charity interests
    interests: str = ""
    selected_category: Optional[str] = None
    recommended_projects: List[Any] = field(default_factory=list)
    selected_project: Optional[Any] = None
    wants_to_donate: bool = False
    
    # Conversation tracking
    consent_given: bool = False
    error_count: int = 0
    max_errors: int = 3
    start_time: float = field(default_factory=time.time)
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    
    @property
    def duration_sec(self) -> float:
        return time.time() - self.start_time
    
    def add_message(self, role: str, content: str) -> None:
        """Add message to conversation history."""
        self.conversation_history.append({"role": role, "content": content})
    
    def is_info_complete(self) -> bool:
        """Check if required info is collected."""
        return bool(self.name) and (bool(self.phone) or not CONFIG.database.store_phone)


# ===========================================
# LLM Response Generators
# ===========================================

class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate_response(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: List[Dict[str, str]] = None
    ) -> str:
        """Generate a natural language response."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider for natural responses."""
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self._client = None
    
    @property
    def client(self):
        if self._client is None and self.api_key:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client
    
    def generate_response(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: List[Dict[str, str]] = None
    ) -> str:
        if not self.client:
            return ""
        
        messages = [{"role": "system", "content": system_prompt}]
        
        if conversation_history:
            messages.extend(conversation_history[-6:])  # Last 6 messages for context
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=200,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"[OpenAI Error]: {e}")
            return ""


class ClaudeProvider(LLMProvider):
    """Anthropic Claude provider for natural responses."""
    
    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
        self._client = None
    
    @property
    def client(self):
        if self._client is None and self.api_key:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                pass
        return self._client
    
    def generate_response(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: List[Dict[str, str]] = None
    ) -> str:
        if not self.client:
            return ""
        
        messages = []
        if conversation_history:
            messages.extend(conversation_history[-6:])
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                system=system_prompt,
                messages=messages
            )
            return response.content[0].text.strip()
        except Exception as e:
            print(f"[Claude Error]: {e}")
            return ""


class FallbackProvider(LLMProvider):
    """Fallback provider using predefined responses (no API needed)."""
    
    def generate_response(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: List[Dict[str, str]] = None
    ) -> str:
        # Returns empty - will use predefined prompts
        return ""


# ===========================================
# Predefined Arabic Prompts
# ===========================================

class ArabicPrompts:
    """Predefined Arabic prompts for each conversation state."""
    
    # System prompt for LLM
    SYSTEM_PROMPT = """أنت مساعد ودود في كشك خيري تفاعلي. تتحدث بالعربية الفصحى مع لمسة خليجية.
مهمتك هي:
1. الترحيب بالزوار بطريقة دافئة
2. جمع أسمائهم وأرقام هواتفهم (بموافقتهم)
3. معرفة اهتماماتهم الخيرية
4. اقتراح مشاريع خيرية مناسبة
كن موجزاً ولطيفاً. لا تتجاوز جملتين في كل رد."""

    # Welcome messages
    WELCOME = {
        "male": "يا هلا والله! نورت الكشك. أنا هنا عشان أساعدك تعرف على مشاريعنا الخيرية.",
        "female": "يا هلا والله! نورتِ الكشك. أنا هنا عشان أساعدك تعرفين على مشاريعنا الخيرية.",
        "neutral": "يا هلا والله! نورت الكشك. أنا هنا عشان أساعدك تعرف على مشاريعنا الخيرية.",
        "returning": "يا هلا {name}! وحشتنا والله. سعيد إني أشوفك مرة ثانية."
    }
    
    # Name collection
    ASK_NAME = "قبل ما نبدأ، وش اسمك الكريم؟"
    ASK_NAME_RETRY = "عفواً ما سمعت زين. ممكن تعيد اسمك؟"
    CONFIRM_NAME = "تمام، يعني أناديك {name}؟"
    NAME_CONFIRMED = "أهلاً وسهلاً {name}!"
    
    # Phone collection
    ASK_PHONE = "لو ما عليك أمر، وش رقم جوالك؟ عشان نقدر نتواصل معك عن المشاريع."
    ASK_PHONE_RETRY = "ما سمعت الرقم زين. ممكن تعيده لي؟"
    CONFIRM_PHONE = "الرقم هو {phone}، صح؟"
    PHONE_CONFIRMED = "تمام، سجلت الرقم."
    SKIP_PHONE = "ما في مشكلة، نكمل بدون رقم."
    
    # Interests
    ASK_INTERESTS = """عندنا مشاريع خيرية متنوعة:
• التعليم ومساعدة الطلاب
• الصحة وعلاج المرضى
• كفالة الأيتام
• إغاثة المحتاجين
• حفر الآبار والمياه
• بناء المساجد
وش المجال اللي يهمك أكثر؟"""
    ASK_INTERESTS_RETRY = "وش نوع المشاريع الخيرية اللي تحب تعرف عنها؟"
    NO_PREFERENCE = "طيب، خليني أعرض عليك أبرز المشاريع عندنا."
    
    # Recommendations
    SHOW_SINGLE = "عندي مشروع حلو يناسب اهتمامك: {project_name}. {description}"
    SHOW_MULTIPLE = "لقيت لك {count} مشاريع تناسب اهتمامك. أيها تبي أعطيك تفاصيل أكثر عنه؟"
    PROJECT_INTRO = "المشروع {num}: {name}"
    
    # Project details
    PROJECT_DETAILS = """{name}
{description}
الهدف: {goal:,} ريال
تم جمع: {raised:,} ريال ({progress}%)
باقي: {remaining:,} ريال"""
    
    # Donation
    ASK_DONATION = "تبي تساهم في هذا المشروع؟"
    DONATION_YES = "الله يجزاك خير! تقدر تتبرع عن طريق الرابط اللي بيوصلك على جوالك."
    DONATION_NO = "إن شاء الله في فرصة قادمة. شكراً على اهتمامك."
    
    # Goodbye
    GOODBYE = "شكراً لزيارتك! جزاك الله خير على اهتمامك بالعمل الخيري."
    GOODBYE_NAME = "شكراً {name}! جزاك الله خير على اهتمامك. نتمنى نشوفك قريب."
    
    # Errors
    ERROR_GENERIC = "عفواً، ما فهمت. ممكن تعيد؟"
    ERROR_TIMEOUT = "ما سمعت شي. تبي نكمل؟"
    ERROR_MAX_RETRIES = "يبدو في مشكلة بالصوت. خلنا نكمل."


# ===========================================
# Response Generator
# ===========================================

class ResponseGenerator:
    """
    Generates natural responses using LLM or fallback to predefined prompts.
    """
    
    def __init__(self, use_llm: bool = True):
        self.use_llm = use_llm
        self._llm: Optional[LLMProvider] = None
        self._init_llm()
    
    def _init_llm(self) -> None:
        """Initialize LLM provider based on available API keys."""
        if not self.use_llm:
            self._llm = FallbackProvider()
            return
        
        # Try OpenAI first
        if os.getenv("OPENAI_API_KEY"):
            self._llm = OpenAIProvider()
            print("[ResponseGenerator] Using OpenAI for natural responses")
            return
        
        # Try Claude
        if os.getenv("ANTHROPIC_API_KEY"):
            self._llm = ClaudeProvider()
            print("[ResponseGenerator] Using Claude for natural responses")
            return
        
        # Fallback
        self._llm = FallbackProvider()
        print("[ResponseGenerator] Using predefined responses (no API key found)")
    
    def generate(
        self,
        state: ConversationState,
        session: VisitorSession,
        user_input: str = "",
        **kwargs
    ) -> str:
        """
        Generate a response for the current state.
        Uses LLM if available, falls back to predefined prompts.
        """
        # Try LLM first
        if self._llm and not isinstance(self._llm, FallbackProvider):
            context = self._build_context(state, session, user_input, **kwargs)
            llm_response = self._llm.generate_response(
                ArabicPrompts.SYSTEM_PROMPT,
                context,
                session.conversation_history
            )
            if llm_response:
                return llm_response
        
        # Fallback to predefined prompts
        return self._get_predefined_response(state, session, **kwargs)
    
    def _build_context(
        self,
        state: ConversationState,
        session: VisitorSession,
        user_input: str,
        **kwargs
    ) -> str:
        """Build context message for LLM."""
        context_parts = [f"الحالة الحالية: {state.name}"]
        
        if session.name:
            context_parts.append(f"اسم الزائر: {session.name}")
        if session.interests:
            context_parts.append(f"اهتماماته: {session.interests}")
        if user_input:
            context_parts.append(f"قال الزائر: {user_input}")
        
        # State-specific instructions
        instructions = {
            ConversationState.WELCOME: "رحب بالزائر بحرارة",
            ConversationState.ASK_NAME: "اسأل عن اسمه بلطف",
            ConversationState.ASK_PHONE: "اطلب رقم جواله",
            ConversationState.ASK_INTERESTS: "اسأل عن اهتماماته الخيرية",
            ConversationState.SHOW_RECOMMENDATIONS: "اعرض المشاريع المناسبة",
            ConversationState.GOODBYE: "ودعه بشكل لطيف",
        }
        
        if state in instructions:
            context_parts.append(f"المطلوب: {instructions[state]}")
        
        return "\n".join(context_parts)
    
    def _get_predefined_response(
        self,
        state: ConversationState,
        session: VisitorSession,
        **kwargs
    ) -> str:
        """Get predefined response for state."""
        
        if state == ConversationState.WELCOME:
            if session.is_returning and session.name:
                return ArabicPrompts.WELCOME["returning"].format(name=session.name)
            gender = session.gender or "neutral"
            return ArabicPrompts.WELCOME.get(gender, ArabicPrompts.WELCOME["neutral"])
        
        elif state == ConversationState.ASK_NAME:
            if session.error_count > 0:
                return ArabicPrompts.ASK_NAME_RETRY
            return ArabicPrompts.ASK_NAME
        
        elif state == ConversationState.CONFIRM_NAME:
            return ArabicPrompts.CONFIRM_NAME.format(name=session.name)
        
        elif state == ConversationState.ASK_PHONE:
            if session.error_count > 0:
                return ArabicPrompts.ASK_PHONE_RETRY
            return ArabicPrompts.ASK_PHONE
        
        elif state == ConversationState.CONFIRM_PHONE:
            return ArabicPrompts.CONFIRM_PHONE.format(phone=session.phone)
        
        elif state == ConversationState.ASK_INTERESTS:
            if session.error_count > 0:
                return ArabicPrompts.ASK_INTERESTS_RETRY
            return ArabicPrompts.ASK_INTERESTS
        
        elif state == ConversationState.SHOW_RECOMMENDATIONS:
            projects = session.recommended_projects
            if not projects:
                return ArabicPrompts.NO_PREFERENCE
            if len(projects) == 1:
                p = projects[0]
                return ArabicPrompts.SHOW_SINGLE.format(
                    project_name=p.name_ar,
                    description=p.description_ar[:100]
                )
            return ArabicPrompts.SHOW_MULTIPLE.format(count=len(projects))
        
        elif state == ConversationState.PROJECT_DETAILS:
            project = session.selected_project or (session.recommended_projects[0] if session.recommended_projects else None)
            if project:
                return ArabicPrompts.PROJECT_DETAILS.format(
                    name=project.name_ar,
                    description=project.description_ar,
                    goal=int(project.goal_amount),
                    raised=int(project.raised_amount),
                    progress=int(project.progress_percent),
                    remaining=int(project.goal_amount - project.raised_amount)
                )
            return ArabicPrompts.NO_PREFERENCE
        
        elif state == ConversationState.ASK_DONATION:
            return ArabicPrompts.ASK_DONATION
        
        elif state == ConversationState.GOODBYE:
            if session.name:
                return ArabicPrompts.GOODBYE_NAME.format(name=session.name)
            return ArabicPrompts.GOODBYE
        
        elif state == ConversationState.ERROR:
            if session.error_count >= session.max_errors:
                return ArabicPrompts.ERROR_MAX_RETRIES
            return ArabicPrompts.ERROR_GENERIC
        
        return ""


# ===========================================
# Input Processor
# ===========================================

class InputProcessor:
    """Processes and validates user input."""
    
    # Arabic to English digit mapping
    ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
    
    @classmethod
    def extract_name(cls, text: str) -> Optional[str]:
        """Extract name from user input."""
        if not text:
            return None
        
        # Clean up
        text = text.strip()
        
        # Remove common prefixes
        prefixes = ["اسمي", "أنا", "انا", "يقولون لي", "اسم"]
        for prefix in prefixes:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        # Return if reasonable length
        if 2 <= len(text) <= 50:
            return text
        
        return None
    
    @classmethod
    def extract_phone(cls, text: str) -> Optional[str]:
        """Extract phone number from user input."""
        if not text:
            return None
        
        # Convert Arabic/Persian digits
        text = text.translate(cls.ARABIC_DIGITS).translate(cls.PERSIAN_DIGITS)
        
        # Handle spoken numbers
        text = text.replace("plus", "+").replace("بلس", "+").replace("زائد", "+")
        
        # Extract digits
        digits = re.sub(r"[^\d+]", "", text)
        
        # Validate phone format (at least 9 digits)
        if len(digits.replace("+", "")) >= 9:
            return digits
        
        return None
    
    @classmethod
    def is_affirmative(cls, text: str) -> Optional[bool]:
        """Check if input is yes/no. Returns True/False/None."""
        if not text:
            return None
        
        text = text.strip().lower()
        
        # Yes words
        yes_words = [
            "نعم", "اي", "إي", "ايه", "ايوه", "أيوه", "آه",
            "موافق", "تمام", "اوكي", "أوكي", "صح", "صحيح",
            "ابشر", "أكيد", "طبعا", "بالتأكيد", "yes", "yeah", "yep", "ok"
        ]
        
        # No words
        no_words = [
            "لا", "لأ", "لاء", "كلا", "مو", "ما",
            "مو موافق", "غلط", "خطأ", "no", "nope", "nah"
        ]
        
        for word in yes_words:
            if word in text:
                return True
        
        for word in no_words:
            if word in text:
                return False
        
        return None
    
    @classmethod
    def extract_interest(cls, text: str) -> Optional[str]:
        """Extract charity interest category from text."""
        if not text:
            return None
        
        text_lower = text.lower()
        
        # Category keywords mapping
        categories = {
            "education": ["تعليم", "مدرسة", "طلاب", "دراسة", "جامعة", "منح", "education", "school", "student"],
            "health": ["صحة", "مستشفى", "علاج", "طبي", "مرضى", "دواء", "health", "hospital", "medical"],
            "orphans": ["يتيم", "أيتام", "كفالة", "أطفال", "orphan", "children"],
            "poverty": ["فقر", "فقراء", "محتاج", "إعانة", "طعام", "غذاء", "poverty", "poor", "food"],
            "water": ["ماء", "مياه", "بئر", "آبار", "سقيا", "water", "well"],
            "mosque": ["مسجد", "جامع", "صلاة", "mosque", "prayer"],
            "emergency": ["طوارئ", "إغاثة", "كارثة", "لاجئين", "emergency", "relief"],
            "environment": ["بيئة", "شجرة", "تشجير", "environment", "tree"]
        }
        
        for category, keywords in categories.items():
            for keyword in keywords:
                if keyword in text or keyword in text_lower:
                    return category
        
        return None


# ===========================================
# Conversation Manager
# ===========================================

class ConversationManager:
    """
    Main conversation manager class.
    Handles state machine, transitions, and response generation.
    """
    
    def __init__(
        self,
        speak_func: Callable[[str], None] = None,
        listen_func: Callable[[], Optional[str]] = None,
        listen_yes_no_func: Callable[[], Optional[bool]] = None,
        use_llm: bool = True
    ):
        """
        Initialize conversation manager.
        
        Args:
            speak_func: Function to speak text (TTS)
            listen_func: Function to listen for speech (STT)
            listen_yes_no_func: Function to listen for yes/no
            use_llm: Whether to use LLM for natural responses
        """
        self.speak = speak_func or (lambda x: print(f"[Robot]: {x}"))
        self.listen = listen_func or (lambda: input("[You]: "))
        self.listen_yes_no = listen_yes_no_func or (lambda: InputProcessor.is_affirmative(input("[You]: ")))
        
        self.state = ConversationState.IDLE
        self.session = VisitorSession()
        self.response_generator = ResponseGenerator(use_llm=use_llm)
        
        # Callbacks
        self.on_state_change: Optional[Callable[[ConversationState], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None
        
        # Charity recommender (lazy loaded)
        self._charity_recommender = None
    
    @property
    def charity_recommender(self):
        """Lazy load charity recommender."""
        if self._charity_recommender is None:
            try:
                from charity_recommender import CHARITY_RECOMMENDER
                self._charity_recommender = CHARITY_RECOMMENDER
            except ImportError:
                pass
        return self._charity_recommender
    
    def reset(self) -> None:
        """Reset conversation state."""
        self.state = ConversationState.IDLE
        self.session = VisitorSession()
    
    def set_state(self, new_state: ConversationState) -> bool:
        """
        Transition to a new state.
        Returns True if transition is valid.
        """
        valid_next = VALID_TRANSITIONS.get(self.state, [])
        
        if new_state not in valid_next and new_state != ConversationState.ERROR:
            print(f"[Warning] Invalid transition: {self.state.name} -> {new_state.name}")
            return False
        
        old_state = self.state
        self.state = new_state
        self.session.error_count = 0  # Reset errors on state change
        
        if self.on_state_change:
            self.on_state_change(new_state)
        
        print(f"[State] {old_state.name} -> {new_state.name}")
        return True
    
    def handle_error(self, error_msg: str = "") -> None:
        """
        Handle conversation error with smart recovery.
        
        Improvements:
        - Faster skip to next state after errors
        - Clearer retry messages
        - Better state recovery
        """
        self.session.error_count += 1
        
        if self.on_error:
            self.on_error(error_msg)
        
        # Quick recovery - reduced from 3 to 2 retries for faster flow
        max_errors = getattr(self, '_max_errors_override', self.session.max_errors)
        
        if self.session.error_count >= max_errors:
            # Smart skip to next major state
            if self.state in [ConversationState.ASK_NAME, ConversationState.CONFIRM_NAME]:
                self.session.name = "زائر"  # Default name
                self.set_state(ConversationState.ASK_PHONE)
            elif self.state in [ConversationState.ASK_PHONE, ConversationState.CONFIRM_PHONE]:
                self.session.phone = ""
                self.set_state(ConversationState.ASK_INTERESTS)
            elif self.state == ConversationState.ASK_INTERESTS:
                # Still show recommendations with default selection
                self.set_state(ConversationState.SHOW_RECOMMENDATIONS)
            elif self.state == ConversationState.SHOW_RECOMMENDATIONS:
                # Skip to goodbye if can't get project selection
                self.set_state(ConversationState.GOODBYE)
            else:
                self.set_state(ConversationState.GOODBYE)
    
    def set_fast_mode(self, enabled: bool = True) -> None:
        """
        Enable fast conversation mode with reduced timeouts and retries.
        """
        if enabled:
            self._max_errors_override = 2  # Fewer retries
            self.session.max_errors = 2
        else:
            self._max_errors_override = 3
            self.session.max_errors = 3
    
    def skip_to_recommendations(self) -> None:
        """
        Skip directly to recommendations (for returning visitors or demos).
        """
        if self.charity_recommender:
            self.session.recommended_projects = self.charity_recommender.get_top_recommendations()
        self.set_state(ConversationState.SHOW_RECOMMENDATIONS)
    
    def set_face_data(self, encoding: Any, gender: Optional[str] = None) -> None:
        """Set detected face data."""
        self.session.face_encoding = encoding
        self.session.gender = gender
    
    def set_returning_visitor(self, name: str, phone: str = "") -> None:
        """Mark visitor as returning."""
        self.session.is_returning = True
        self.session.name = name
        self.session.phone = phone
        self.session.name_confirmed = True
        self.session.phone_confirmed = bool(phone)
    
    # ===========================================
    # State Handlers
    # ===========================================
    
    def do_welcome(self) -> None:
        """Welcome state handler."""
        response = self.response_generator.generate(
            ConversationState.WELCOME,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # Transition
        if self.session.is_returning:
            self.set_state(ConversationState.ASK_INTERESTS)
        else:
            self.set_state(ConversationState.ASK_NAME)
    
    def do_ask_name(self) -> Optional[str]:
        """Ask for name and process response."""
        response = self.response_generator.generate(
            ConversationState.ASK_NAME,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # Listen for response
        user_input = self.listen()
        
        if user_input:
            self.session.add_message("user", user_input)
            name = InputProcessor.extract_name(user_input)
            
            if name:
                self.session.name = name
                self.set_state(ConversationState.CONFIRM_NAME)
                return name
        
        self.handle_error("Could not extract name")
        return None
    
    def do_confirm_name(self) -> bool:
        """Confirm the extracted name."""
        response = self.response_generator.generate(
            ConversationState.CONFIRM_NAME,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # Listen for yes/no
        result = self.listen_yes_no()
        
        if result is True:
            self.session.name_confirmed = True
            confirm_msg = ArabicPrompts.NAME_CONFIRMED.format(name=self.session.name)
            self.speak(confirm_msg)
            self.set_state(ConversationState.ASK_PHONE)
            return True
        elif result is False:
            self.session.name = ""
            self.set_state(ConversationState.ASK_NAME)
            return False
        
        # Unclear - try again
        self.handle_error("Unclear confirmation")
        return False
    
    def do_ask_phone(self) -> Optional[str]:
        """Ask for phone number and process response."""
        if not CONFIG.database.store_phone:
            self.speak(ArabicPrompts.SKIP_PHONE)
            self.set_state(ConversationState.ASK_INTERESTS)
            return ""
        
        response = self.response_generator.generate(
            ConversationState.ASK_PHONE,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # Listen for response
        user_input = self.listen()
        
        if user_input:
            self.session.add_message("user", user_input)
            
            # Check if user wants to skip
            if InputProcessor.is_affirmative(user_input) is False:
                self.speak(ArabicPrompts.SKIP_PHONE)
                self.set_state(ConversationState.ASK_INTERESTS)
                return ""
            
            phone = InputProcessor.extract_phone(user_input)
            
            if phone:
                self.session.phone = phone
                self.set_state(ConversationState.CONFIRM_PHONE)
                return phone
        
        self.handle_error("Could not extract phone")
        return None
    
    def do_confirm_phone(self) -> bool:
        """Confirm the extracted phone number."""
        response = self.response_generator.generate(
            ConversationState.CONFIRM_PHONE,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # Listen for yes/no
        result = self.listen_yes_no()
        
        if result is True:
            self.session.phone_confirmed = True
            self.speak(ArabicPrompts.PHONE_CONFIRMED)
            self.set_state(ConversationState.ASK_INTERESTS)
            return True
        elif result is False:
            self.session.phone = ""
            self.set_state(ConversationState.ASK_PHONE)
            return False
        
        # Unclear - proceed anyway
        self.session.phone_confirmed = True
        self.set_state(ConversationState.ASK_INTERESTS)
        return True
    
    def do_ask_interests(self) -> Optional[str]:
        """Ask about charity interests."""
        response = self.response_generator.generate(
            ConversationState.ASK_INTERESTS,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # Listen for response
        user_input = self.listen()
        
        if user_input:
            self.session.add_message("user", user_input)
            self.session.interests = user_input
            
            # Extract category
            category = InputProcessor.extract_interest(user_input)
            self.session.selected_category = category
            
            # Get recommendations
            if self.charity_recommender:
                if category:
                    self.session.recommended_projects = self.charity_recommender.recommend_by_category(category)
                else:
                    self.session.recommended_projects = self.charity_recommender.recommend_by_interest(user_input)
            
            self.set_state(ConversationState.SHOW_RECOMMENDATIONS)
            return user_input
        
        # No response - show top recommendations
        self.speak(ArabicPrompts.NO_PREFERENCE)
        if self.charity_recommender:
            self.session.recommended_projects = self.charity_recommender.get_top_recommendations()
        self.set_state(ConversationState.SHOW_RECOMMENDATIONS)
        return ""
    
    def do_show_recommendations(self) -> None:
        """Show charity recommendations."""
        projects = self.session.recommended_projects
        
        if not projects:
            self.speak(ArabicPrompts.NO_PREFERENCE)
            self.set_state(ConversationState.GOODBYE)
            return
        
        response = self.response_generator.generate(
            ConversationState.SHOW_RECOMMENDATIONS,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        # List projects if multiple
        if len(projects) > 1:
            for i, project in enumerate(projects[:3], 1):
                intro = ArabicPrompts.PROJECT_INTRO.format(num=i, name=project.name_ar)
                self.speak(intro)
                time.sleep(0.5)
        
        # Get user's choice
        user_input = self.listen()
        
        if user_input:
            self.session.add_message("user", user_input)
            
            # Try to match project
            for i, project in enumerate(projects):
                if (project.name_ar in user_input or 
                    str(i + 1) in user_input or
                    any(num in user_input for num in ["أول", "ثاني", "ثالث"][:i+1])):
                    self.session.selected_project = project
                    self.set_state(ConversationState.PROJECT_DETAILS)
                    return
        
        # Default to first project or goodbye
        if projects:
            self.session.selected_project = projects[0]
            self.set_state(ConversationState.PROJECT_DETAILS)
        else:
            self.set_state(ConversationState.GOODBYE)
    
    def do_project_details(self) -> None:
        """Show detailed project information."""
        response = self.response_generator.generate(
            ConversationState.PROJECT_DETAILS,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        self.set_state(ConversationState.ASK_DONATION)
    
    def do_ask_donation(self) -> None:
        """Ask about donation interest."""
        response = self.response_generator.generate(
            ConversationState.ASK_DONATION,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        result = self.listen_yes_no()
        
        if result is True:
            self.session.wants_to_donate = True
            self.speak(ArabicPrompts.DONATION_YES)
        else:
            self.speak(ArabicPrompts.DONATION_NO)
        
        self.set_state(ConversationState.GOODBYE)
    
    def do_goodbye(self) -> None:
        """Say goodbye."""
        response = self.response_generator.generate(
            ConversationState.GOODBYE,
            self.session
        )
        self.speak(response)
        self.session.add_message("assistant", response)
        
        self.set_state(ConversationState.COMPLETED)
    
    # ===========================================
    # Main Loop
    # ===========================================
    
    def step(self) -> bool:
        """
        Execute one step of the conversation.
        Returns True if conversation should continue.
        """
        if self.state == ConversationState.COMPLETED:
            return False
        
        try:
            if self.state == ConversationState.IDLE:
                self.set_state(ConversationState.WELCOME)
            
            elif self.state == ConversationState.WELCOME:
                self.do_welcome()
            
            elif self.state == ConversationState.ASK_NAME:
                self.do_ask_name()
            
            elif self.state == ConversationState.CONFIRM_NAME:
                self.do_confirm_name()
            
            elif self.state == ConversationState.ASK_PHONE:
                self.do_ask_phone()
            
            elif self.state == ConversationState.CONFIRM_PHONE:
                self.do_confirm_phone()
            
            elif self.state == ConversationState.ASK_INTERESTS:
                self.do_ask_interests()
            
            elif self.state == ConversationState.SHOW_RECOMMENDATIONS:
                self.do_show_recommendations()
            
            elif self.state == ConversationState.PROJECT_DETAILS:
                self.do_project_details()
            
            elif self.state == ConversationState.ASK_DONATION:
                self.do_ask_donation()
            
            elif self.state == ConversationState.GOODBYE:
                self.do_goodbye()
            
            elif self.state == ConversationState.ERROR:
                response = self.response_generator.generate(ConversationState.ERROR, self.session)
                self.speak(response)
                # Recovery logic handled in handle_error
            
        except Exception as e:
            print(f"[ConversationManager Error]: {e}")
            self.handle_error(str(e))
        
        return self.state != ConversationState.COMPLETED
    
    def run(self) -> VisitorSession:
        """
        Run the complete conversation flow.
        Returns the final session data.
        """
        print("\n" + "=" * 50)
        print("Starting Conversation")
        print("=" * 50 + "\n")
        
        while self.step():
            pass
        
        print("\n" + "=" * 50)
        print("Conversation Completed")
        print(f"Duration: {self.session.duration_sec:.1f} seconds")
        print("=" * 50 + "\n")
        
        return self.session


# ===========================================
# Factory Function
# ===========================================

def create_conversation_manager(
    speak_func: Callable[[str], None] = None,
    listen_func: Callable[[], Optional[str]] = None,
    listen_yes_no_func: Callable[[], Optional[bool]] = None,
    use_llm: bool = True
) -> ConversationManager:
    """
    Factory function to create a ConversationManager.
    
    Args:
        speak_func: TTS function
        listen_func: STT function
        listen_yes_no_func: Yes/No STT function
        use_llm: Whether to use LLM for natural responses
    
    Returns:
        Configured ConversationManager instance
    """
    return ConversationManager(
        speak_func=speak_func,
        listen_func=listen_func,
        listen_yes_no_func=listen_yes_no_func,
        use_llm=use_llm
    )


# ===========================================
# CLI Demo
# ===========================================

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("Conversation Manager Demo")
    print("=" * 50)
    
    # Create manager with console I/O
    manager = ConversationManager(use_llm=False)
    
    # Run conversation
    session = manager.run()
    
    # Print summary
    print("\n--- Session Summary ---")
    print(f"Name: {session.name}")
    print(f"Phone: {session.phone}")
    print(f"Interests: {session.interests}")
    print(f"Projects shown: {len(session.recommended_projects)}")
    print(f"Wants to donate: {session.wants_to_donate}")
