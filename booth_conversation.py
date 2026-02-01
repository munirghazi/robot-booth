"""
Conversation flow logic for the interactive booth robot.
Manages the state machine for visitor interactions, from greeting to charity recommendations.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from booth_charity import (
    CHARITY_DB,
    CharityProject,
    format_category_list_ar,
    format_charity_intro_ar,
    format_donation_thanks_ar,
    format_multiple_recommendations_ar,
    format_no_preference_ar,
    format_project_details_ar,
    format_project_recommendation_ar,
)


class ConversationPhase(Enum):
    """Phases of the conversation flow."""
    IDLE = auto()                    # Waiting for visitor
    DETECTING_FACE = auto()          # Looking for a face
    GREETING = auto()                # Initial greeting
    CHECKING_KNOWN = auto()          # Checking if we know this person
    WELCOME_BACK = auto()            # Greeting a returning visitor
    ASK_CONSENT = auto()             # Asking for data collection consent
    COLLECT_NAME = auto()            # Getting visitor's name
    COLLECT_PHONE = auto()           # Getting visitor's phone
    SAVING_DATA = auto()             # Saving visitor data
    CHARITY_INTRO = auto()           # Introducing charity options
    ASK_INTEREST = auto()            # Asking about charity interests
    PRESENTING_RECOMMENDATIONS = auto()  # Showing recommended projects
    PROJECT_DETAILS = auto()         # Showing details of a specific project
    ASK_MORE_INFO = auto()           # Asking if they want more info
    FAREWELL = auto()                # Saying goodbye
    DONE = auto()                    # Conversation complete


@dataclass
class VisitorData:
    """Holds collected visitor information."""
    face_encoding: Optional[object] = None
    name: str = ""
    phone: str = ""
    gender: Optional[str] = None  # "male" | "female" | None
    is_returning: bool = False
    gave_consent: bool = False
    interests: str = ""
    selected_category: Optional[str] = None
    recommended_projects: list[CharityProject] = field(default_factory=list)
    selected_project: Optional[CharityProject] = None


@dataclass
class ConversationState:
    """Manages the current state of a conversation."""
    phase: ConversationPhase = ConversationPhase.IDLE
    visitor: VisitorData = field(default_factory=VisitorData)
    attempt_count: int = 0
    max_attempts: int = 3
    start_time: float = field(default_factory=time.time)
    last_speech: str = ""
    error_message: str = ""

    def reset(self) -> None:
        """Reset state for a new conversation."""
        self.phase = ConversationPhase.IDLE
        self.visitor = VisitorData()
        self.attempt_count = 0
        self.start_time = time.time()
        self.last_speech = ""
        self.error_message = ""


# --- Arabic Prompts ---
class Prompts:
    """All Arabic prompts used in the conversation."""
    
    # Greetings
    WELCOME_MALE = "يا هلا بالأستاذ! نورت."
    WELCOME_FEMALE = "يا هلا بالأستاذة! نورتِ."
    WELCOME_NEUTRAL = "يا هلا! نورت."
    WELCOME_BACK = "يا هلا {name}! سعيد بشوفتك مرة ثانية."
    
    # Face detection
    LOOK_AT_CAMERA = "لو سمحت، طالع الكاميرا لحظة."
    FACE_NOT_FOUND = "ما قدرت أشوف وجهك بوضوح. ممكن تقرب شوي وتطالع الكاميرا؟"
    
    # Consent
    ASK_CONSENT = (
        "إذا تسمح، أبي أسجل اسمك ورقم جوالك عشان أتعرف عليك المرة الجاية. "
        "إذا موافق قل نعم، وإذا ما ودك قل لا."
    )
    ASK_CONSENT_RETRY = "ما سمعتك زين. قل نعم إذا موافق، أو لا إذا ما ودك."
    CONSENT_DECLINED = "تمام وعلى راحتك. ما راح أحفظ أي بيانات."
    
    # Data collection
    ASK_NAME = "وش تحب أناديك؟"
    ASK_NAME_RETRY = "ما سمعت الاسم زين. ممكن تعيده لي؟"
    ASK_PHONE = "لو سمحت، رقم جوالك؟"
    ASK_PHONE_RETRY = "ما سمعت الرقم زين. ممكن تعيده لي؟"
    DATA_SAVED = "تم، حفظت بياناتك."
    
    # Charity
    CHARITY_INTRO = "عندنا مشاريع خيرية كثيرة وحابين نعرفك عليها."
    ASK_INTEREST = "عندنا مجالات مثل: التعليم، الصحة، كفالة الأيتام، مكافحة الفقر، المياه، المساجد، والإغاثة. وش المجال اللي يهمك؟"
    ASK_INTEREST_RETRY = "ما سمعتك زين. وش المجال اللي تبي تعرف عنه أكثر؟"
    NO_PREFERENCE = "طيب، خليني أعطيك أبرز المشاريع اللي عندنا."
    ASK_MORE_DETAILS = "تبي أعطيك تفاصيل أكثر عن أي مشروع؟"
    WHICH_PROJECT = "وش المشروع اللي تبي تعرف عنه أكثر؟"
    NO_PROJECTS_FOUND = "ما لقيت مشاريع مناسبة حاليًا، بس عندنا مشاريع ثانية ممكن تهمك."
    
    # Farewell
    THANK_YOU = "شكرًا لك! جزاك الله خير على اهتمامك بالخير."
    THANK_YOU_NAME = "شكرًا لك يا {name}! جزاك الله خير على اهتمامك بالخير."
    GOODBYE = "مع السلامة، ويومك سعيد!"
    GOODBYE_NAME = "مع السلامة يا {name}، ويومك سعيد!"


class ConversationManager:
    """
    Manages the conversation flow with visitors.
    Provides a clean interface for the main robot loop to drive conversations.
    """

    def __init__(
        self,
        speak_func: Callable[[str], None],
        listen_yes_no_func: Callable[[int, float], Optional[bool]],
        listen_func: Callable[[int, float, str], Optional[str]],
    ):
        """
        Initialize with speech functions.
        
        Args:
            speak_func: Function to speak text (TTS)
            listen_yes_no_func: Function to listen for yes/no (returns True/False/None)
            listen_func: Function to listen for general speech (returns text or None)
        """
        self.speak = speak_func
        self.listen_yes_no = listen_yes_no_func
        self.listen = listen_func
        self.state = ConversationState()
        self.charity_db = CHARITY_DB

    def reset(self) -> None:
        """Reset for a new conversation."""
        self.state.reset()

    def get_phase(self) -> ConversationPhase:
        """Get current conversation phase."""
        return self.state.phase

    def set_phase(self, phase: ConversationPhase) -> None:
        """Set conversation phase."""
        self.state.phase = phase
        self.state.attempt_count = 0

    def set_face_data(self, encoding: object, gender: Optional[str] = None) -> None:
        """Set face data from detection."""
        self.state.visitor.face_encoding = encoding
        self.state.visitor.gender = gender

    def set_returning_visitor(self, name: str, phone: str = "") -> None:
        """Mark visitor as returning with their data."""
        self.state.visitor.is_returning = True
        self.state.visitor.name = name
        self.state.visitor.phone = phone

    def get_greeting(self) -> str:
        """Get appropriate greeting based on visitor gender."""
        gender = self.state.visitor.gender
        if gender == "male":
            return Prompts.WELCOME_MALE
        elif gender == "female":
            return Prompts.WELCOME_FEMALE
        return Prompts.WELCOME_NEUTRAL

    def get_welcome_back(self) -> str:
        """Get welcome back message for returning visitor."""
        name = self.state.visitor.name or "صديقي"
        return Prompts.WELCOME_BACK.format(name=name)

    def get_farewell(self) -> str:
        """Get farewell message."""
        name = self.state.visitor.name
        if name:
            return Prompts.GOODBYE_NAME.format(name=name)
        return Prompts.GOODBYE

    def get_thank_you(self) -> str:
        """Get thank you message."""
        name = self.state.visitor.name
        if name:
            return Prompts.THANK_YOU_NAME.format(name=name)
        return Prompts.THANK_YOU

    # --- Conversation Step Handlers ---

    def do_greeting(self) -> None:
        """Perform initial greeting."""
        if self.state.visitor.is_returning:
            self.speak(self.get_welcome_back())
            self.set_phase(ConversationPhase.CHARITY_INTRO)
        else:
            self.speak(self.get_greeting())
            self.set_phase(ConversationPhase.ASK_CONSENT)

    def do_ask_consent(self) -> Optional[bool]:
        """
        Ask for consent and listen for response.
        Returns True if consented, False if declined, None if unclear.
        """
        if self.state.attempt_count == 0:
            self.speak(Prompts.ASK_CONSENT)
        else:
            self.speak(Prompts.ASK_CONSENT_RETRY)

        time.sleep(0.5)
        result = self.listen_yes_no(9, 5.0)
        self.state.attempt_count += 1

        if result is True:
            self.state.visitor.gave_consent = True
            self.set_phase(ConversationPhase.COLLECT_NAME)
            return True
        elif result is False:
            self.speak(Prompts.CONSENT_DECLINED)
            self.set_phase(ConversationPhase.CHARITY_INTRO)
            return False
        elif self.state.attempt_count >= self.state.max_attempts:
            self.speak(Prompts.CONSENT_DECLINED)
            self.set_phase(ConversationPhase.CHARITY_INTRO)
            return False

        return None

    def do_collect_name(self) -> Optional[str]:
        """
        Collect visitor's name.
        Returns the name if collected, None if failed.
        """
        if self.state.attempt_count == 0:
            self.speak(Prompts.ASK_NAME)
        else:
            self.speak(Prompts.ASK_NAME_RETRY)

        time.sleep(0.4)
        name = self.listen(15, 4.0, "ar-SA")
        self.state.attempt_count += 1

        if name and name.strip():
            self.state.visitor.name = name.strip()
            self.set_phase(ConversationPhase.COLLECT_PHONE)
            return name
        elif self.state.attempt_count >= self.state.max_attempts:
            self.state.visitor.name = "زائر"
            self.set_phase(ConversationPhase.COLLECT_PHONE)
            return "زائر"

        return None

    def do_collect_phone(self) -> Optional[str]:
        """
        Collect visitor's phone number.
        Returns the phone if collected, None if failed.
        """
        if self.state.attempt_count == 0:
            self.speak(Prompts.ASK_PHONE)
        else:
            self.speak(Prompts.ASK_PHONE_RETRY)

        time.sleep(0.4)
        phone = self.listen(18, 4.0, "ar-SA")
        self.state.attempt_count += 1

        if phone:
            self.state.visitor.phone = phone.strip()
            self.set_phase(ConversationPhase.SAVING_DATA)
            return phone
        elif self.state.attempt_count >= self.state.max_attempts:
            self.state.visitor.phone = "—"
            self.set_phase(ConversationPhase.SAVING_DATA)
            return "—"

        return None

    def do_saving_complete(self) -> None:
        """Notify that data was saved and move to charity intro."""
        self.speak(Prompts.DATA_SAVED)
        self.set_phase(ConversationPhase.CHARITY_INTRO)

    def do_charity_intro(self) -> None:
        """Introduce charity options."""
        self.speak(Prompts.CHARITY_INTRO)
        time.sleep(0.3)
        self.set_phase(ConversationPhase.ASK_INTEREST)

    def do_ask_interest(self) -> Optional[str]:
        """
        Ask about charity interests.
        Returns the interest text if collected.
        """
        if self.state.attempt_count == 0:
            self.speak(Prompts.ASK_INTEREST)
        else:
            self.speak(Prompts.ASK_INTEREST_RETRY)

        time.sleep(0.5)
        interest = self.listen(15, 5.0, "ar-SA")
        self.state.attempt_count += 1

        if interest and interest.strip():
            self.state.visitor.interests = interest.strip()
            # Find category and get recommendations
            category = self.charity_db.find_category_from_text(interest)
            self.state.visitor.selected_category = category

            if category:
                projects = self.charity_db.recommend_by_category(category)
            else:
                projects = self.charity_db.recommend_by_interest(interest)

            self.state.visitor.recommended_projects = projects
            self.set_phase(ConversationPhase.PRESENTING_RECOMMENDATIONS)
            return interest
        elif self.state.attempt_count >= self.state.max_attempts:
            # No preference - show top recommendations
            self.speak(Prompts.NO_PREFERENCE)
            projects = self.charity_db.get_top_recommendations()
            self.state.visitor.recommended_projects = projects
            self.set_phase(ConversationPhase.PRESENTING_RECOMMENDATIONS)
            return ""

        return None

    def do_present_recommendations(self) -> None:
        """Present charity recommendations."""
        projects = self.state.visitor.recommended_projects

        if not projects:
            self.speak(Prompts.NO_PROJECTS_FOUND)
            projects = self.charity_db.get_top_recommendations()
            self.state.visitor.recommended_projects = projects

        if len(projects) == 1:
            # Single recommendation - give details
            self.speak(format_project_details_ar(projects[0]))
            self.state.visitor.selected_project = projects[0]
        else:
            # Multiple recommendations - list them
            message = format_multiple_recommendations_ar(projects)
            self.speak(message)

        self.set_phase(ConversationPhase.ASK_MORE_INFO)

    def do_ask_more_info(self) -> Optional[bool]:
        """
        Ask if visitor wants more information.
        Returns True if yes, False if no, None if unclear.
        """
        if len(self.state.visitor.recommended_projects) > 1:
            self.speak(Prompts.WHICH_PROJECT)
        else:
            self.speak(Prompts.ASK_MORE_DETAILS)

        time.sleep(0.5)

        if len(self.state.visitor.recommended_projects) > 1:
            # Listen for project selection
            response = self.listen(10, 4.0, "ar-SA")
            if response:
                # Try to match to a project
                for project in self.state.visitor.recommended_projects:
                    if (project.name_ar in response or 
                        any(word in response for word in project.name_ar.split())):
                        self.state.visitor.selected_project = project
                        self.set_phase(ConversationPhase.PROJECT_DETAILS)
                        return True

                # Try number matching (المشروع الأول، الثاني، etc.)
                numbers = ["أول", "ثاني", "ثالث", "1", "2", "3", "واحد", "اثنين", "ثلاث"]
                for i, num_word in enumerate(numbers[:len(self.state.visitor.recommended_projects)]):
                    if num_word in response:
                        idx = i % len(self.state.visitor.recommended_projects)
                        self.state.visitor.selected_project = self.state.visitor.recommended_projects[idx]
                        self.set_phase(ConversationPhase.PROJECT_DETAILS)
                        return True

            self.set_phase(ConversationPhase.FAREWELL)
            return False
        else:
            result = self.listen_yes_no(8, 4.0)
            if result is True:
                self.set_phase(ConversationPhase.PROJECT_DETAILS)
                return True
            else:
                self.set_phase(ConversationPhase.FAREWELL)
                return False

    def do_project_details(self) -> None:
        """Present detailed information about selected project."""
        project = self.state.visitor.selected_project
        if project:
            self.speak(format_project_details_ar(project))
        self.set_phase(ConversationPhase.FAREWELL)

    def do_farewell(self) -> None:
        """Say goodbye to the visitor."""
        self.speak(self.get_thank_you())
        time.sleep(0.3)
        self.speak(self.get_farewell())
        self.set_phase(ConversationPhase.DONE)

    # --- Main Step Function ---

    def step(self) -> bool:
        """
        Execute one step of the conversation.
        Returns True if conversation should continue, False if done.
        """
        phase = self.state.phase

        if phase == ConversationPhase.DONE:
            return False

        elif phase == ConversationPhase.GREETING:
            self.do_greeting()

        elif phase == ConversationPhase.ASK_CONSENT:
            self.do_ask_consent()

        elif phase == ConversationPhase.COLLECT_NAME:
            self.do_collect_name()

        elif phase == ConversationPhase.COLLECT_PHONE:
            self.do_collect_phone()

        elif phase == ConversationPhase.SAVING_DATA:
            self.do_saving_complete()

        elif phase == ConversationPhase.CHARITY_INTRO:
            self.do_charity_intro()

        elif phase == ConversationPhase.ASK_INTEREST:
            self.do_ask_interest()

        elif phase == ConversationPhase.PRESENTING_RECOMMENDATIONS:
            self.do_present_recommendations()

        elif phase == ConversationPhase.ASK_MORE_INFO:
            self.do_ask_more_info()

        elif phase == ConversationPhase.PROJECT_DETAILS:
            self.do_project_details()

        elif phase == ConversationPhase.FAREWELL:
            self.do_farewell()

        return self.state.phase != ConversationPhase.DONE


# --- Utility Functions ---

def create_conversation_manager(speak_func, listen_yes_no_func, listen_func) -> ConversationManager:
    """Factory function to create a ConversationManager."""
    return ConversationManager(speak_func, listen_yes_no_func, listen_func)
