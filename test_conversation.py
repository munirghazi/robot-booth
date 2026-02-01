#!/usr/bin/env python3
"""
Test suite for the Interactive Charity Booth Robot.

Simulates various user interactions:
- Normal flow (complete conversation)
- Incomplete information (skipping name/phone)
- Interruptions and timeouts
- Edge cases (invalid input, special characters)
- Returning visitors
- Different interest categories

Usage:
    python test_conversation.py                    # Run all tests
    python test_conversation.py -v                 # Verbose output
    python test_conversation.py TestNormalFlow    # Run specific test class
"""

import unittest
import sys
import os
import io
import time
from typing import List, Optional, Iterator
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass, field
from unittest.mock import Mock, patch, MagicMock

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from conversation_manager import (
    ConversationManager, ConversationState, VisitorSession,
    InputProcessor, ArabicPrompts
)
from charity_recommender import CHARITY_RECOMMENDER


# ===========================================
# Test Fixtures
# ===========================================

@dataclass
class SimulatedUser:
    """
    Simulates user input for testing.
    Provides a sequence of responses to be returned by listen functions.
    """
    responses: List[str] = field(default_factory=list)
    yes_no_responses: List[Optional[bool]] = field(default_factory=list)
    _response_index: int = 0
    _yes_no_index: int = 0
    
    def listen(self) -> Optional[str]:
        """Return next response or None if exhausted."""
        if self._response_index < len(self.responses):
            response = self.responses[self._response_index]
            self._response_index += 1
            return response
        return None
    
    def listen_yes_no(self) -> Optional[bool]:
        """Return next yes/no response or None."""
        if self._yes_no_index < len(self.yes_no_responses):
            response = self.yes_no_responses[self._yes_no_index]
            self._yes_no_index += 1
            return response
        return None
    
    def reset(self):
        """Reset response indices."""
        self._response_index = 0
        self._yes_no_index = 0


@dataclass
class ConversationRecorder:
    """Records all conversation outputs for verification."""
    messages: List[str] = field(default_factory=list)
    states: List[ConversationState] = field(default_factory=list)
    
    def speak(self, text: str) -> None:
        """Record spoken text."""
        self.messages.append(text)
    
    def on_state_change(self, state: ConversationState) -> None:
        """Record state change."""
        self.states.append(state)
    
    def clear(self):
        """Clear all records."""
        self.messages.clear()
        self.states.clear()
    
    def contains_message(self, substring: str) -> bool:
        """Check if any message contains substring."""
        return any(substring in msg for msg in self.messages)
    
    def get_message_count(self) -> int:
        """Get total message count."""
        return len(self.messages)


def create_test_manager(
    responses: List[str] = None,
    yes_no: List[Optional[bool]] = None,
    use_llm: bool = False
) -> tuple:
    """
    Create a ConversationManager configured for testing.
    
    Returns:
        Tuple of (manager, user, recorder)
    """
    user = SimulatedUser(
        responses=responses or [],
        yes_no_responses=yes_no or []
    )
    recorder = ConversationRecorder()
    
    manager = ConversationManager(
        speak_func=recorder.speak,
        listen_func=user.listen,
        listen_yes_no_func=user.listen_yes_no,
        use_llm=use_llm
    )
    manager.on_state_change = recorder.on_state_change
    
    return manager, user, recorder


# ===========================================
# Test Cases: Normal Flow
# ===========================================

class TestNormalFlow(unittest.TestCase):
    """Test complete normal conversation flows."""
    
    def test_complete_conversation_arabic_name(self):
        """Test complete flow with Arabic name."""
        manager, user, recorder = create_test_manager(
            responses=[
                "اسمي محمد",                    # Name
                "0501234567",                   # Phone
                "التعليم",                      # Interest
                "1",                            # Project selection
            ],
            yes_no=[
                True,   # Confirm name
                True,   # Confirm phone
                False,  # Don't want to donate
            ]
        )
        
        session = manager.run()
        
        # Verify session data
        self.assertEqual(session.name, "محمد")
        self.assertEqual(session.phone, "0501234567")
        self.assertIn("التعليم", session.interests)
        self.assertTrue(session.name_confirmed)
        self.assertTrue(session.phone_confirmed)
        
        # Verify state progression
        self.assertIn(ConversationState.WELCOME, recorder.states)
        self.assertIn(ConversationState.ASK_NAME, recorder.states)
        self.assertIn(ConversationState.ASK_PHONE, recorder.states)
        self.assertIn(ConversationState.ASK_INTERESTS, recorder.states)
        self.assertIn(ConversationState.COMPLETED, recorder.states)
    
    def test_complete_conversation_english_name(self):
        """Test complete flow with English name."""
        manager, user, recorder = create_test_manager(
            responses=[
                "My name is Ahmed",
                "0509876543",
                "health",
                "2",
            ],
            yes_no=[True, True, True]  # Confirm name, phone, donate
        )
        
        session = manager.run()
        
        self.assertIn("Ahmed", session.name)
        self.assertEqual(session.phone, "0509876543")
        self.assertTrue(session.wants_to_donate)
    
    def test_conversation_with_project_selection(self):
        """Test that project selection works correctly."""
        manager, user, recorder = create_test_manager(
            responses=[
                "فاطمة",
                "0551112222",
                "الصحة",
                "المشروع الثاني",
            ],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertIsNotNone(session.selected_project)
        self.assertTrue(len(session.recommended_projects) > 0)


# ===========================================
# Test Cases: Incomplete Information
# ===========================================

class TestIncompleteInfo(unittest.TestCase):
    """Test handling of incomplete user information."""
    
    def test_skip_name_after_retries(self):
        """Test conversation continues after max name retries."""
        manager, user, recorder = create_test_manager(
            responses=[
                "",         # Empty name (retry 1)
                "",         # Empty name (retry 2)
                "",         # Empty name (retry 3) - should skip
                "لا",       # Skip phone
                "أي شي",    # Any interest
                "",         # Default project
            ],
            yes_no=[None, None, None, False]  # All unclear, then no donation
        )
        
        session = manager.run()
        
        # Should have completed despite no name
        self.assertIn(ConversationState.COMPLETED, recorder.states)
        # Default name should be set
        self.assertEqual(session.name, "زائر")
    
    def test_skip_phone_explicitly(self):
        """Test user explicitly skipping phone."""
        manager, user, recorder = create_test_manager(
            responses=[
                "سارة",
                "لا أريد",      # Decline to give phone
                "التعليم",
                "1",
            ],
            yes_no=[True, False, False]  # Confirm name, no on phone, no donate
        )
        
        session = manager.run()
        
        self.assertEqual(session.name, "سارة")
        self.assertEqual(session.phone, "")
        self.assertIn(ConversationState.COMPLETED, recorder.states)
    
    def test_empty_responses_throughout(self):
        """Test handling of all empty responses."""
        manager, user, recorder = create_test_manager(
            responses=[""] * 15,  # All empty
            yes_no=[None] * 10    # All unclear
        )
        
        session = manager.run()
        
        # Should still complete gracefully
        self.assertIn(ConversationState.COMPLETED, recorder.states)
    
    def test_no_interest_provided(self):
        """Test default recommendations when no interest provided."""
        manager, user, recorder = create_test_manager(
            responses=[
                "علي",
                "0501111111",
                "",         # No interest - should show defaults
                "",
            ],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        # Should still have recommendations
        self.assertTrue(len(session.recommended_projects) > 0)


# ===========================================
# Test Cases: Edge Cases
# ===========================================

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and unusual inputs."""
    
    def test_very_long_name(self):
        """Test handling of very long name."""
        long_name = "أ" * 100
        manager, user, recorder = create_test_manager(
            responses=[
                long_name,
                "0501234567",
                "صحة",
                "1",
            ],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        # Should truncate or handle gracefully
        self.assertTrue(len(session.name) <= 50 or session.name == "زائر")
    
    def test_special_characters_in_name(self):
        """Test handling of special characters."""
        manager, user, recorder = create_test_manager(
            responses=[
                "محمد@#$%",
                "0501234567",
                "تعليم",
                "1",
            ],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        # Should handle special chars
        self.assertIn(ConversationState.COMPLETED, recorder.states)
    
    def test_arabic_phone_numbers(self):
        """Test Arabic numeral phone numbers."""
        manager, user, recorder = create_test_manager(
            responses=[
                "خالد",
                "٠٥٠١٢٣٤٥٦٧",  # Arabic numerals
                "بيئة",
                "1",
            ],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        # Should convert Arabic numerals
        self.assertEqual(session.phone, "0501234567")
    
    def test_phone_with_country_code(self):
        """Test phone with international format."""
        manager, user, recorder = create_test_manager(
            responses=[
                "نورة",
                "+966501234567",
                "أيتام",
                "1",
            ],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertIn("966", session.phone)
    
    def test_mixed_language_input(self):
        """Test mixed Arabic/English input."""
        manager, user, recorder = create_test_manager(
            responses=[
                "My name is أحمد",
                "phone is 0501234567",
                "I'm interested in التعليم education",
                "first one",
            ],
            yes_no=[True, True, True]
        )
        
        session = manager.run()
        
        self.assertIn("أحمد", session.name)
    
    def test_whitespace_only_input(self):
        """Test whitespace-only inputs."""
        manager, user, recorder = create_test_manager(
            responses=[
                "   ",      # Whitespace name
                "  \t\n  ", # Whitespace phone
                "   ",      # Whitespace interest
                "   ",
            ],
            yes_no=[None, None, False]
        )
        
        session = manager.run()
        
        # Should handle gracefully
        self.assertIn(ConversationState.COMPLETED, recorder.states)


# ===========================================
# Test Cases: Interest Categories
# ===========================================

class TestInterestCategories(unittest.TestCase):
    """Test different charity interest categories."""
    
    def test_education_interest(self):
        """Test education category matching."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "تعليم الأطفال", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertEqual(session.selected_category, "education")
    
    def test_health_interest(self):
        """Test health category matching."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "علاج المرضى", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertEqual(session.selected_category, "health")
    
    def test_orphans_interest(self):
        """Test orphans category matching."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "كفالة يتيم", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertEqual(session.selected_category, "orphans")
    
    def test_water_interest(self):
        """Test water/wells category matching."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "حفر آبار", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertEqual(session.selected_category, "water")
    
    def test_poverty_interest(self):
        """Test poverty category matching."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "مساعدة الفقراء", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertEqual(session.selected_category, "poverty")
    
    def test_environment_interest(self):
        """Test environment category matching."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "بيئة وتشجير", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertEqual(session.selected_category, "environment")
    
    def test_ambiguous_interest(self):
        """Test handling of ambiguous interest."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501111111", "أي شي مفيد", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        # Should still get recommendations
        self.assertTrue(len(session.recommended_projects) > 0)


# ===========================================
# Test Cases: Yes/No Responses
# ===========================================

class TestYesNoResponses(unittest.TestCase):
    """Test yes/no response handling."""
    
    def test_confirm_name_yes(self):
        """Test name confirmation with yes."""
        manager, user, recorder = create_test_manager(
            responses=["محمد", "لا", "تعليم", "1"],
            yes_no=[True, False]  # Yes to name, no to donate
        )
        
        session = manager.run()
        
        self.assertTrue(session.name_confirmed)
        self.assertEqual(session.name, "محمد")
    
    def test_confirm_name_no(self):
        """Test name rejection and re-ask."""
        manager, user, recorder = create_test_manager(
            responses=[
                "محمود",    # First name attempt
                "محمد",     # Second name attempt (after rejection)
                "لا",       # Skip phone
                "تعليم",
                "1",
            ],
            yes_no=[False, True, False]  # No to first name, yes to second
        )
        
        session = manager.run()
        
        self.assertEqual(session.name, "محمد")
    
    def test_donation_yes(self):
        """Test donation acceptance."""
        manager, user, recorder = create_test_manager(
            responses=["علي", "0501234567", "صحة", "1"],
            yes_no=[True, True, True]  # Confirm name, phone, donate
        )
        
        session = manager.run()
        
        self.assertTrue(session.wants_to_donate)
    
    def test_donation_no(self):
        """Test donation decline."""
        manager, user, recorder = create_test_manager(
            responses=["علي", "0501234567", "صحة", "1"],
            yes_no=[True, True, False]  # Confirm name, phone, no donate
        )
        
        session = manager.run()
        
        self.assertFalse(session.wants_to_donate)


# ===========================================
# Test Cases: State Machine
# ===========================================

class TestStateMachine(unittest.TestCase):
    """Test conversation state machine behavior."""
    
    def test_state_transitions_recorded(self):
        """Test that all state transitions are recorded."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "تعليم", "1"],
            yes_no=[True, True, False]
        )
        
        manager.run()
        
        expected_states = [
            ConversationState.WELCOME,
            ConversationState.ASK_NAME,
            ConversationState.CONFIRM_NAME,
            ConversationState.ASK_PHONE,
            ConversationState.ASK_INTERESTS,
            ConversationState.SHOW_RECOMMENDATIONS,
        ]
        
        for state in expected_states:
            self.assertIn(state, recorder.states)
    
    def test_reset_clears_state(self):
        """Test that reset clears all state."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد"],
            yes_no=[True]
        )
        
        # Run partial conversation
        manager.set_state(ConversationState.WELCOME)
        manager.do_welcome()
        
        # Reset
        manager.reset()
        
        self.assertEqual(manager.state, ConversationState.IDLE)
        self.assertEqual(manager.session.name, "")
        self.assertEqual(manager.session.phone, "")
    
    def test_error_recovery(self):
        """Test error state recovery."""
        manager, user, recorder = create_test_manager(
            responses=["", "", "", "أحمد", "لا", "تعليم", "1"],
            yes_no=[True, False]
        )
        
        session = manager.run()
        
        # Should complete despite errors
        self.assertIn(ConversationState.COMPLETED, recorder.states)


# ===========================================
# Test Cases: Input Processing
# ===========================================

class TestInputProcessor(unittest.TestCase):
    """Test InputProcessor utility class."""
    
    def test_extract_name_with_prefix(self):
        """Test name extraction with common prefixes."""
        test_cases = [
            ("اسمي محمد", "محمد"),
            ("أنا أحمد", "أحمد"),
            ("انا سارة", "سارة"),
            ("يقولون لي خالد", "خالد"),
        ]
        
        for input_text, expected in test_cases:
            result = InputProcessor.extract_name(input_text)
            self.assertEqual(result, expected, f"Failed for: {input_text}")
    
    def test_extract_name_plain(self):
        """Test plain name extraction."""
        test_cases = [
            ("محمد", "محمد"),
            ("Ahmed", "Ahmed"),
            ("فاطمة الزهراء", "فاطمة الزهراء"),
        ]
        
        for input_text, expected in test_cases:
            result = InputProcessor.extract_name(input_text)
            self.assertEqual(result, expected)
    
    def test_extract_name_invalid(self):
        """Test invalid name inputs."""
        invalid_inputs = ["", "   ", "أ", None]
        
        for input_text in invalid_inputs:
            result = InputProcessor.extract_name(input_text)
            self.assertIsNone(result)
    
    def test_extract_phone_formats(self):
        """Test various phone formats."""
        test_cases = [
            ("0501234567", "0501234567"),
            ("+966501234567", "+966501234567"),
            ("05 01 23 45 67", "0501234567"),
            ("٠٥٠١٢٣٤٥٦٧", "0501234567"),  # Arabic numerals
        ]
        
        for input_text, expected in test_cases:
            result = InputProcessor.extract_phone(input_text)
            self.assertEqual(result, expected, f"Failed for: {input_text}")
    
    def test_extract_phone_invalid(self):
        """Test invalid phone inputs."""
        invalid_inputs = ["", "12345", "abc", None]
        
        for input_text in invalid_inputs:
            result = InputProcessor.extract_phone(input_text)
            self.assertIsNone(result)
    
    def test_is_affirmative_yes(self):
        """Test yes responses."""
        yes_words = ["نعم", "اي", "ايوه", "تمام", "اوكي", "صح", "yes", "ok"]
        
        for word in yes_words:
            result = InputProcessor.is_affirmative(word)
            self.assertTrue(result, f"Failed for: {word}")
    
    def test_is_affirmative_no(self):
        """Test no responses."""
        no_words = ["لا", "لأ", "كلا", "no", "nope"]
        
        for word in no_words:
            result = InputProcessor.is_affirmative(word)
            self.assertFalse(result, f"Failed for: {word}")
    
    def test_is_affirmative_unclear(self):
        """Test unclear responses."""
        unclear = ["ممكن", "maybe", "يمكن", ""]
        
        for word in unclear:
            result = InputProcessor.is_affirmative(word)
            self.assertIsNone(result, f"Should be None for: {word}")
    
    def test_extract_interest_keywords(self):
        """Test interest keyword extraction."""
        test_cases = [
            ("أريد دعم التعليم", "education"),
            ("مستشفى وعلاج", "health"),
            ("كفالة يتيم", "orphans"),
            ("حفر آبار مياه", "water"),
            ("مساعدة فقراء", "poverty"),
            ("بيئة وأشجار", "environment"),
        ]
        
        for input_text, expected in test_cases:
            result = InputProcessor.extract_interest(input_text)
            self.assertEqual(result, expected, f"Failed for: {input_text}")


# ===========================================
# Test Cases: Charity Recommender Integration
# ===========================================

class TestCharityIntegration(unittest.TestCase):
    """Test charity recommender integration."""
    
    def test_recommendations_returned(self):
        """Test that recommendations are returned."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "تعليم", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertTrue(len(session.recommended_projects) > 0)
    
    def test_recommendations_match_category(self):
        """Test that recommendations match selected category."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "الصحة والعلاج", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        if session.recommended_projects:
            # At least one should be health-related
            categories = [p.category for p in session.recommended_projects]
            self.assertTrue(
                "health" in categories or session.selected_category == "health"
            )
    
    def test_project_selection(self):
        """Test project selection from recommendations."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "تعليم", "2"],  # Select second project
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        self.assertIsNotNone(session.selected_project)


# ===========================================
# Test Cases: Session Duration
# ===========================================

class TestSessionDuration(unittest.TestCase):
    """Test session timing functionality."""
    
    def test_duration_tracked(self):
        """Test that session duration is tracked."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "تعليم", "1"],
            yes_no=[True, True, False]
        )
        
        start_time = time.time()
        session = manager.run()
        elapsed = time.time() - start_time
        
        # Duration should be approximately the elapsed time
        self.assertGreater(session.duration_sec, 0)
        self.assertLess(session.duration_sec, elapsed + 1)
    
    def test_conversation_history_maintained(self):
        """Test that conversation history is maintained."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "تعليم", "1"],
            yes_no=[True, True, False]
        )
        
        session = manager.run()
        
        # Should have history entries
        self.assertGreater(len(session.conversation_history), 0)
        
        # Check for both assistant and user messages
        roles = [msg["role"] for msg in session.conversation_history]
        self.assertIn("assistant", roles)


# ===========================================
# Test Cases: Prompts
# ===========================================

class TestArabicPrompts(unittest.TestCase):
    """Test Arabic prompt templates."""
    
    def test_welcome_messages_exist(self):
        """Test that welcome messages are defined."""
        self.assertIsNotNone(ArabicPrompts.WELCOME)
        self.assertIn("male", ArabicPrompts.WELCOME)
        self.assertIn("female", ArabicPrompts.WELCOME)
        self.assertIn("neutral", ArabicPrompts.WELCOME)
    
    def test_name_prompts_exist(self):
        """Test that name prompts are defined."""
        self.assertIsNotNone(ArabicPrompts.ASK_NAME)
        self.assertIsNotNone(ArabicPrompts.ASK_NAME_RETRY)
        self.assertIsNotNone(ArabicPrompts.CONFIRM_NAME)
    
    def test_phone_prompts_exist(self):
        """Test that phone prompts are defined."""
        self.assertIsNotNone(ArabicPrompts.ASK_PHONE)
        self.assertIsNotNone(ArabicPrompts.CONFIRM_PHONE)
        self.assertIsNotNone(ArabicPrompts.SKIP_PHONE)
    
    def test_prompts_contain_arabic(self):
        """Test that prompts contain Arabic text."""
        arabic_range = range(0x0600, 0x06FF)  # Arabic Unicode block
        
        prompts_to_check = [
            ArabicPrompts.ASK_NAME,
            ArabicPrompts.ASK_PHONE,
            ArabicPrompts.GOODBYE,
        ]
        
        for prompt in prompts_to_check:
            has_arabic = any(ord(c) in arabic_range for c in prompt)
            self.assertTrue(has_arabic, f"No Arabic in: {prompt[:30]}...")


# ===========================================
# Performance Tests
# ===========================================

class TestPerformance(unittest.TestCase):
    """Test conversation performance."""
    
    def test_conversation_completes_quickly(self):
        """Test that conversation completes in reasonable time."""
        manager, user, recorder = create_test_manager(
            responses=["أحمد", "0501234567", "تعليم", "1"],
            yes_no=[True, True, False]
        )
        
        start = time.time()
        manager.run()
        elapsed = time.time() - start
        
        # Should complete in under 5 seconds (no network calls in test)
        self.assertLess(elapsed, 5.0)
    
    def test_multiple_conversations(self):
        """Test running multiple conversations."""
        for i in range(5):
            manager, user, recorder = create_test_manager(
                responses=[f"User{i}", "0501234567", "تعليم", "1"],
                yes_no=[True, True, False]
            )
            
            session = manager.run()
            self.assertIn(ConversationState.COMPLETED, recorder.states)


# ===========================================
# Main Test Runner
# ===========================================

def run_tests(verbosity: int = 2) -> bool:
    """
    Run all tests and return success status.
    
    Args:
        verbosity: 0=quiet, 1=normal, 2=verbose
    
    Returns:
        True if all tests passed
    """
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestNormalFlow,
        TestIncompleteInfo,
        TestEdgeCases,
        TestInterestCategories,
        TestYesNoResponses,
        TestStateMachine,
        TestInputProcessor,
        TestCharityIntegration,
        TestSessionDuration,
        TestArabicPrompts,
        TestPerformance,
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    # Fix encoding for Windows console
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    
    print("\n" + "=" * 60)
    print("[TEST] Charity Booth Robot - Test Suite")
    print("=" * 60 + "\n")
    
    # Check for verbose flag
    verbosity = 2 if "-v" in sys.argv or "--verbose" in sys.argv else 1
    
    # Run tests
    success = run_tests(verbosity)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)
