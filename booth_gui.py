"""
Interactive Charity Booth Robot - Enhanced GUI Interface

A modern PyQt6 interface with:
- Animated robot avatar with expressions
- Chat-style text bubbles
- Conversation flow progress indicator
- Charity cards with images
- Status indicators and animations
"""
from __future__ import annotations

import sys
import os
import warnings
import math
import threading
import time
import random
from enum import Enum
from dataclasses import dataclass
from typing import Optional, List, Callable
from queue import Queue

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    cv2 = None

try:
    warnings.filterwarnings(
        "ignore",
        message="pkg_resources is deprecated as an API.*",
        category=UserWarning
    )
    import face_recognition
    HAS_FACE_RECOGNITION = True
except ImportError:
    HAS_FACE_RECOGNITION = False
    face_recognition = None

# Try PyQt6 first, fall back to PyQt5
try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QTextEdit, QLineEdit, QFrame, QScrollArea,
        QProgressBar, QGroupBox, QGridLayout, QSplitter, QSizePolicy,
        QMessageBox, QComboBox, QSpinBox, QGraphicsDropShadowEffect,
        QStackedWidget, QDialog, QListWidget, QListWidgetItem, QFormLayout,
        QTextEdit, QCheckBox
    )
    from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QSize, QPropertyAnimation, QEasingCurve, QPoint, QRect, QRectF
    from PyQt6.QtGui import QFont, QColor, QPalette, QIcon, QPixmap, QPainter, QPen, QBrush, QLinearGradient, QPainterPath, QRadialGradient
    PYQT_VERSION = 6
except ImportError:
    try:
        from PyQt5.QtWidgets import (
            QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
            QLabel, QPushButton, QTextEdit, QLineEdit, QFrame, QScrollArea,
            QProgressBar, QGroupBox, QGridLayout, QSplitter, QSizePolicy,
            QMessageBox, QComboBox, QSpinBox, QGraphicsDropShadowEffect,
            QStackedWidget, QDialog, QListWidget, QListWidgetItem, QFormLayout,
            QTextEdit, QCheckBox
        )
        from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QSize, QPropertyAnimation, QEasingCurve, QPoint, QRect, QRectF
        from PyQt5.QtGui import QFont, QColor, QPalette, QIcon, QPixmap, QPainter, QPen, QBrush, QLinearGradient, QPainterPath, QRadialGradient
        PYQT_VERSION = 5
    except ImportError:
        print("Error: PyQt6 or PyQt5 is required. Install with: pip install PyQt6")
        sys.exit(1)


# ===========================================
# Status Enum
# ===========================================

class RobotStatus(Enum):
    """Robot operational status."""
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    ERROR = "error"
    PAUSED = "paused"


class ConversationPhase(Enum):
    """Conversation flow phases."""
    WELCOME = 0
    NAME = 1
    PHONE = 2
    INTERESTS = 3
    RECOMMENDATIONS = 4
    GOODBYE = 5


# ===========================================
# Color Theme
# ===========================================

@dataclass
class Theme:
    """Color theme for the UI."""
    # Base colors - Deep space theme
    bg_primary: str = "#0a0e14"
    bg_secondary: str = "#11151c"
    bg_tertiary: str = "#1a1f29"
    bg_card: str = "#151a24"
    
    # Accent colors - Vibrant gradients
    accent_primary: str = "#00d4ff"
    accent_secondary: str = "#7c3aed"
    accent_tertiary: str = "#f472b6"
    accent_success: str = "#10b981"
    accent_warning: str = "#f59e0b"
    accent_error: str = "#ef4444"
    
    # Gradient stops
    gradient_start: str = "#00d4ff"
    gradient_end: str = "#7c3aed"
    
    # Text colors
    text_primary: str = "#f0f4f8"
    text_secondary: str = "#94a3b8"
    text_muted: str = "#64748b"
    
    # Status colors
    status_idle: str = "#64748b"
    status_listening: str = "#10b981"
    status_processing: str = "#f59e0b"
    status_speaking: str = "#00d4ff"
    status_error: str = "#ef4444"
    
    # Category colors
    cat_environment: str = "#22c55e"
    cat_education: str = "#3b82f6"
    cat_health: str = "#ef4444"
    cat_poverty: str = "#f59e0b"
    cat_animals: str = "#ec4899"
    
    # Chat bubble colors
    bubble_robot: str = "#1e293b"
    bubble_user: str = "#0f766e"


THEME = Theme()
USER_ROLE = Qt.ItemDataRole.UserRole if PYQT_VERSION == 6 else Qt.UserRole


# ===========================================
# Stylesheet
# ===========================================

def get_stylesheet() -> str:
    """Generate the complete stylesheet."""
    return f"""
        QMainWindow {{
            background-color: {THEME.bg_primary};
        }}
        
        QWidget {{
            background-color: transparent;
            color: {THEME.text_primary};
            font-family: 'Segoe UI', 'SF Pro Display', 'Noto Sans Arabic', Arial, sans-serif;
        }}
        
        QGroupBox {{
            background-color: {THEME.bg_secondary};
            border: 1px solid {THEME.bg_tertiary};
            border-radius: 16px;
            margin-top: 14px;
            padding: 20px;
            font-weight: 600;
            font-size: 14px;
        }}
        
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 4px 16px;
            color: {THEME.text_primary};
        }}
        
        QPushButton {{
            background-color: {THEME.bg_tertiary};
            color: {THEME.text_primary};
            border: none;
            border-radius: 10px;
            padding: 14px 28px;
            font-weight: 600;
            font-size: 14px;
            min-height: 24px;
        }}
        
        QPushButton:hover {{
            background-color: {THEME.accent_primary};
            color: {THEME.bg_primary};
        }}
        
        QPushButton:pressed {{
            background-color: {THEME.accent_secondary};
        }}
        
        QPushButton:disabled {{
            background-color: {THEME.bg_tertiary};
            color: {THEME.text_muted};
        }}
        
        QPushButton#startBtn {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {THEME.accent_success}, stop:1 #059669);
            font-size: 16px;
            padding: 18px 36px;
            color: white;
        }}
        
        QPushButton#startBtn:hover {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #34d399, stop:1 {THEME.accent_success});
        }}
        
        QPushButton#stopBtn {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {THEME.accent_error}, stop:1 #dc2626);
            font-size: 16px;
            padding: 18px 36px;
            color: white;
        }}
        
        QPushButton#stopBtn:hover {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #f87171, stop:1 {THEME.accent_error});
        }}
        
        QLineEdit {{
            background-color: {THEME.bg_tertiary};
            color: {THEME.text_primary};
            border: 2px solid {THEME.bg_tertiary};
            border-radius: 12px;
            padding: 14px 18px;
            font-size: 14px;
            selection-background-color: {THEME.accent_primary};
        }}
        
        QLineEdit:focus {{
            border-color: {THEME.accent_primary};
        }}
        
        QLabel {{
            color: {THEME.text_primary};
            font-size: 14px;
        }}
        
        QLabel#titleLabel {{
            font-size: 28px;
            font-weight: 700;
            color: {THEME.accent_primary};
        }}
        
        QScrollArea {{
            background-color: transparent;
            border: none;
        }}
        
        QScrollBar:vertical {{
            background-color: {THEME.bg_secondary};
            width: 8px;
            border-radius: 4px;
        }}
        
        QScrollBar::handle:vertical {{
            background-color: {THEME.bg_tertiary};
            border-radius: 4px;
            min-height: 30px;
        }}
        
        QScrollBar::handle:vertical:hover {{
            background-color: {THEME.text_muted};
        }}
        
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        
        QProgressBar {{
            background-color: {THEME.bg_tertiary};
            border: none;
            border-radius: 6px;
            height: 12px;
            text-align: center;
        }}
        
        QProgressBar::chunk {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {THEME.gradient_start}, stop:1 {THEME.gradient_end});
            border-radius: 6px;
        }}
    """


# ===========================================
# Animated Robot Avatar
# ===========================================

class RobotAvatar(QWidget):
    """Animated robot avatar with expressions."""
    
    def __init__(self, size: int = 180, parent=None):
        super().__init__(parent)
        self._size = size
        self._status = RobotStatus.IDLE
        self._blink_state = 0  # 0 = open, 1-3 = closing/opening
        self._talk_frame = 0
        self._bounce_offset = 0
        self._wave_angle = 0
        self._pulse_size = 0
        self._eye_target = (0, 0)  # For eye tracking
        
        self.setFixedSize(size + 40, size + 40)
        
        # Animation timers
        self._blink_timer = QTimer(self)
        self._blink_timer.timeout.connect(self._do_blink)
        self._blink_timer.start(3000)  # Blink every 3 seconds
        
        self._animation_timer = QTimer(self)
        self._animation_timer.timeout.connect(self._animate)
        self._animation_timer.start(50)
        
        self._talk_timer = QTimer(self)
        self._talk_timer.timeout.connect(self._animate_talk)
    
    def set_status(self, status: RobotStatus):
        """Set robot status and adjust animation."""
        self._status = status
        
        if status == RobotStatus.SPEAKING:
            self._talk_timer.start(100)
        else:
            self._talk_timer.stop()
            self._talk_frame = 0
        
        self.update()
    
    def _do_blink(self):
        """Trigger a blink animation."""
        self._blink_state = 1
        QTimer.singleShot(50, lambda: self._set_blink(2))
        QTimer.singleShot(100, lambda: self._set_blink(3))
        QTimer.singleShot(150, lambda: self._set_blink(0))
    
    def _set_blink(self, state: int):
        self._blink_state = state
        self.update()
    
    def _animate(self):
        """Main animation loop."""
        # Bounce animation for listening
        if self._status == RobotStatus.LISTENING:
            self._bounce_offset = math.sin(time.time() * 4) * 5
        else:
            self._bounce_offset *= 0.9
        
        # Pulse for processing
        if self._status == RobotStatus.PROCESSING:
            self._pulse_size = (math.sin(time.time() * 6) + 1) * 8
        else:
            self._pulse_size *= 0.9
        
        # Wave motion
        self._wave_angle = math.sin(time.time() * 2) * 10
        
        self.update()
    
    def _animate_talk(self):
        """Animate mouth for speaking."""
        self._talk_frame = (self._talk_frame + 1) % 4
        self.update()
    
    def paintEvent(self, event):
        """Paint the robot avatar."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        cx = self.width() // 2
        cy = self.height() // 2 + int(self._bounce_offset)
        size = self._size
        
        # Glow effect for active states
        if self._status in [RobotStatus.LISTENING, RobotStatus.PROCESSING, RobotStatus.SPEAKING]:
            glow_color = QColor(THEME.accent_primary)
            glow_color.setAlpha(50)
            glow_size = size + 30 + int(self._pulse_size)
            
            gradient = QRadialGradient(cx, cy, glow_size // 2)
            gradient.setColorAt(0, glow_color)
            gradient.setColorAt(1, QColor(0, 0, 0, 0))
            painter.setBrush(gradient)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(cx - glow_size // 2, cy - glow_size // 2, glow_size, glow_size)
        
        # Robot body (head)
        head_gradient = QLinearGradient(cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)
        head_gradient.setColorAt(0, QColor("#2d3748"))
        head_gradient.setColorAt(1, QColor("#1a202c"))
        
        painter.setBrush(head_gradient)
        painter.setPen(QPen(QColor(THEME.accent_primary), 3))
        
        # Rounded rectangle head
        head_rect = QRectF(cx - size // 2, cy - size // 2, size, size * 0.9)
        painter.drawRoundedRect(head_rect, 30, 30)
        
        # Antenna
        antenna_x = cx
        antenna_top = cy - size // 2 - 25
        painter.setPen(QPen(QColor(THEME.text_muted), 4))
        painter.drawLine(antenna_x, int(cy - size // 2), antenna_x, int(antenna_top + 10))
        
        # Antenna ball
        antenna_color = QColor(THEME.accent_primary) if self._status != RobotStatus.IDLE else QColor(THEME.text_muted)
        if self._status == RobotStatus.LISTENING:
            antenna_color = QColor(THEME.status_listening)
        elif self._status == RobotStatus.PROCESSING:
            antenna_color = QColor(THEME.status_processing)
        elif self._status == RobotStatus.SPEAKING:
            antenna_color = QColor(THEME.status_speaking)
        
        painter.setBrush(antenna_color)
        painter.setPen(Qt.PenStyle.NoPen)
        ball_size = 14 + int(self._pulse_size / 2)
        painter.drawEllipse(antenna_x - ball_size // 2, int(antenna_top), ball_size, ball_size)
        
        # Face plate
        face_gradient = QLinearGradient(cx - size // 3, cy - size // 4, cx + size // 3, cy + size // 4)
        face_gradient.setColorAt(0, QColor("#1e293b"))
        face_gradient.setColorAt(1, QColor("#0f172a"))
        
        painter.setBrush(face_gradient)
        painter.setPen(QPen(QColor(THEME.bg_tertiary), 2))
        face_rect = QRectF(cx - size // 2.5, cy - size // 3, size // 1.25, size // 1.8)
        painter.drawRoundedRect(face_rect, 15, 15)
        
        # Eyes
        eye_y = cy - size // 8
        eye_spacing = size // 4
        eye_width = size // 6
        eye_height = eye_width if self._blink_state == 0 else max(4, eye_width - self._blink_state * (eye_width // 3))
        
        # Eye glow
        for ex in [cx - eye_spacing, cx + eye_spacing]:
            eye_glow = QRadialGradient(ex, eye_y, eye_width)
            eye_glow.setColorAt(0, QColor(THEME.accent_primary))
            eye_glow.setColorAt(0.5, QColor(THEME.accent_primary))
            eye_glow.setColorAt(1, QColor(0, 0, 0, 0))
            painter.setBrush(eye_glow)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(ex - eye_width, int(eye_y - eye_height // 2), eye_width * 2, int(eye_height))
        
        # Eye pupils (follow mouse conceptually)
        pupil_size = eye_width // 2
        for ex in [cx - eye_spacing, cx + eye_spacing]:
            painter.setBrush(QColor("#0f172a"))
            pupil_x = ex + self._eye_target[0] * 3
            pupil_y = eye_y + self._eye_target[1] * 2
            painter.drawEllipse(int(pupil_x - pupil_size // 2), int(pupil_y - pupil_size // 2), pupil_size, pupil_size)
            
            # Highlight
            painter.setBrush(QColor(255, 255, 255, 200))
            painter.drawEllipse(int(pupil_x - pupil_size // 4), int(pupil_y - pupil_size // 3), pupil_size // 3, pupil_size // 3)
        
        # Mouth
        mouth_y = cy + size // 6
        mouth_width = size // 3
        
        if self._status == RobotStatus.SPEAKING:
            # Animated talking mouth
            mouth_heights = [8, 16, 24, 16]
            mouth_height = mouth_heights[self._talk_frame]
            
            painter.setBrush(QColor("#0f172a"))
            painter.setPen(QPen(QColor(THEME.accent_primary), 2))
            painter.drawRoundedRect(cx - mouth_width // 2, mouth_y - mouth_height // 2, mouth_width, mouth_height, 8, 8)
            
            # Inner glow
            painter.setBrush(QColor(THEME.accent_primary))
            painter.setPen(Qt.PenStyle.NoPen)
            if mouth_height > 10:
                painter.drawRoundedRect(
                    int(cx - mouth_width // 3),
                    int(mouth_y - mouth_height // 4),
                    int(mouth_width / 1.5),
                    int(mouth_height / 2),
                    4,
                    4
                )
        
        elif self._status == RobotStatus.LISTENING:
            # Open listening mouth
            painter.setBrush(QColor(THEME.status_listening + "40"))
            painter.setPen(QPen(QColor(THEME.status_listening), 2))
            painter.drawEllipse(cx - 15, mouth_y - 10, 30, 20)
        
        elif self._status == RobotStatus.ERROR:
            # Sad mouth
            path = QPainterPath()
            path.moveTo(cx - mouth_width // 2, mouth_y)
            path.quadTo(cx, mouth_y + 15, cx + mouth_width // 2, mouth_y)
            painter.setPen(QPen(QColor(THEME.accent_error), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        
        else:
            # Neutral smile
            path = QPainterPath()
            path.moveTo(cx - mouth_width // 2, mouth_y)
            path.quadTo(cx, mouth_y - 10, cx + mouth_width // 2, mouth_y)
            painter.setPen(QPen(QColor(THEME.accent_primary), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        
        # Ear pieces
        for side in [-1, 1]:
            ear_x = cx + side * (size // 2 + 5)
            painter.setBrush(QColor("#2d3748"))
            painter.setPen(QPen(QColor(THEME.accent_primary), 2))
            painter.drawRoundedRect(ear_x - 8, cy - 15, 16, 30, 5, 5)
        
        # Status text below
        painter.setPen(QColor(THEME.text_secondary))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        status_texts = {
            RobotStatus.IDLE: "Ready",
            RobotStatus.LISTENING: "Listening...",
            RobotStatus.PROCESSING: "Thinking...",
            RobotStatus.SPEAKING: "Speaking...",
            RobotStatus.ERROR: "Error!",
        }
        text = status_texts.get(self._status, "")
        text_rect = QRectF(0, cy + size // 2 + 5, self.width(), 20)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)


# ===========================================
# Chat Bubble Widget
# ===========================================

class ChatBubble(QFrame):
    """Chat-style message bubble."""
    
    def __init__(self, text: str, is_robot: bool = True, timestamp: str = "", parent=None):
        super().__init__(parent)
        self.is_robot = is_robot
        self._setup_ui(text, timestamp)
    
    def _setup_ui(self, text: str, timestamp: str):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(4)
        
        # Bubble container
        bubble = QFrame()
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(16, 12, 16, 12)
        bubble_layout.setSpacing(4)
        
        # Avatar and name row
        header = QHBoxLayout()
        
        avatar_text = "🤖" if self.is_robot else "👤"
        name = "Robot" if self.is_robot else "You"
        
        avatar_label = QLabel(avatar_text)
        avatar_label.setStyleSheet("font-size: 20px;")
        
        name_label = QLabel(name)
        name_label.setStyleSheet(f"""
            font-weight: 600;
            font-size: 12px;
            color: {THEME.accent_primary if self.is_robot else THEME.accent_success};
        """)
        
        time_label = QLabel(timestamp)
        time_label.setStyleSheet(f"font-size: 10px; color: {THEME.text_muted};")
        
        header.addWidget(avatar_label)
        header.addWidget(name_label)
        header.addStretch()
        header.addWidget(time_label)
        
        # Message text
        msg_label = QLabel(text)
        msg_label.setWordWrap(True)
        msg_label.setStyleSheet(f"""
            font-size: 14px;
            color: {THEME.text_primary};
            line-height: 1.5;
        """)
        
        bubble_layout.addLayout(header)
        bubble_layout.addWidget(msg_label)
        
        # Bubble styling
        bg_color = THEME.bubble_robot if self.is_robot else THEME.bubble_user
        border_color = THEME.accent_primary if self.is_robot else THEME.accent_success
        align = "left" if self.is_robot else "right"
        margin = "margin-right: 50px;" if self.is_robot else "margin-left: 50px;"
        
        bubble.setStyleSheet(f"""
            QFrame {{
                background-color: {bg_color};
                border-radius: 16px;
                border: 1px solid {border_color}40;
                {margin}
            }}
        """)
        
        # Add shadow
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(0, 0, 0, 60))
        shadow.setOffset(0, 4)
        bubble.setGraphicsEffect(shadow)
        
        layout.addWidget(bubble, alignment=Qt.AlignmentFlag.AlignLeft if self.is_robot else Qt.AlignmentFlag.AlignRight)


# ===========================================
# Conversation Flow Progress
# ===========================================

class ConversationProgress(QWidget):
    """Visual progress indicator for conversation flow."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_phase = 0
        self._phases = [
            ("👋", "Welcome"),
            ("📝", "Name"),
            ("📱", "Phone"),
            ("💝", "Interests"),
            ("🎁", "Recommendations"),
            ("👋", "Goodbye")
        ]
        self._animation_progress = 0
        
        self.setFixedHeight(100)
        
        # Animation timer
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(30)
    
    def set_phase(self, phase: int):
        """Set current conversation phase."""
        self._current_phase = min(phase, len(self._phases) - 1)
        self.update()
    
    def _animate(self):
        """Animation loop."""
        self._animation_progress = (self._animation_progress + 2) % 360
        self.update()
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        width = self.width()
        height = self.height()
        
        num_phases = len(self._phases)
        step_width = (width - 80) / (num_phases - 1)
        start_x = 40
        center_y = height // 2 - 10
        
        # Draw connecting line
        for i in range(num_phases - 1):
            x1 = start_x + i * step_width
            x2 = start_x + (i + 1) * step_width
            
            if i < self._current_phase:
                # Completed - gradient line
                gradient = QLinearGradient(x1, center_y, x2, center_y)
                gradient.setColorAt(0, QColor(THEME.accent_primary))
                gradient.setColorAt(1, QColor(THEME.accent_secondary))
                painter.setPen(QPen(QBrush(gradient), 4))
            else:
                painter.setPen(QPen(QColor(THEME.bg_tertiary), 4))
            
            painter.drawLine(int(x1 + 20), center_y, int(x2 - 20), center_y)
        
        # Draw phase circles
        for i, (emoji, label) in enumerate(self._phases):
            x = start_x + i * step_width
            
            # Circle size
            circle_size = 44 if i == self._current_phase else 36
            
            # Background
            if i < self._current_phase:
                # Completed
                gradient = QRadialGradient(x, center_y, circle_size // 2)
                gradient.setColorAt(0, QColor(THEME.accent_primary))
                gradient.setColorAt(1, QColor(THEME.accent_secondary))
                painter.setBrush(gradient)
                painter.setPen(Qt.PenStyle.NoPen)
            elif i == self._current_phase:
                # Current - animated glow
                glow_size = circle_size + 10 + math.sin(self._animation_progress * 0.05) * 5
                glow = QRadialGradient(x, center_y, glow_size // 2)
                glow.setColorAt(0, QColor(THEME.accent_primary + "60"))
                glow.setColorAt(1, QColor(0, 0, 0, 0))
                painter.setBrush(glow)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(int(x - glow_size // 2), int(center_y - glow_size // 2), int(glow_size), int(glow_size))
                
                gradient = QRadialGradient(x, center_y, circle_size // 2)
                gradient.setColorAt(0, QColor(THEME.accent_primary))
                gradient.setColorAt(1, QColor(THEME.accent_secondary))
                painter.setBrush(gradient)
                painter.setPen(QPen(QColor(THEME.accent_primary), 3))
            else:
                # Future
                painter.setBrush(QColor(THEME.bg_tertiary))
                painter.setPen(QPen(QColor(THEME.text_muted), 2))
            
            painter.drawEllipse(int(x - circle_size // 2), int(center_y - circle_size // 2), circle_size, circle_size)
            
            # Emoji
            painter.setPen(QColor(THEME.text_primary))
            font = QFont("Segoe UI Emoji", 14 if i == self._current_phase else 12)
            painter.setFont(font)
            painter.drawText(QRectF(x - 20, center_y - 12, 40, 24), Qt.AlignmentFlag.AlignCenter, emoji)
            
            # Label
            painter.setPen(QColor(THEME.text_primary if i <= self._current_phase else THEME.text_muted))
            font = QFont("Segoe UI", 10, QFont.Weight.Bold if i == self._current_phase else QFont.Weight.Normal)
            painter.setFont(font)
            painter.drawText(QRectF(x - 40, center_y + 25, 80, 20), Qt.AlignmentFlag.AlignCenter, label)


# ===========================================
# Charity Card with Image
# ===========================================

class CharityCard(QFrame):
    """Enhanced charity card with image placeholder."""
    
    clicked = pyqtSignal(dict)
    
    def __init__(self, project: dict, parent=None):
        super().__init__(parent)
        self.project = project
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hovered = False
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Image placeholder
        image_frame = QFrame()
        image_frame.setFixedHeight(120)
        
        category = self.project.get("category", "")
        cat_colors = {
            "environment": ("#22c55e", "#166534", "🌳🌿🌱"),
            "education": ("#3b82f6", "#1e40af", "📚✏️🎓"),
            "health": ("#ef4444", "#991b1b", "🏥💊❤️"),
            "poverty": ("#f59e0b", "#b45309", "🤝🏠🍞"),
            "animals": ("#ec4899", "#9d174d", "🐾🦁🐕"),
        }
        colors = cat_colors.get(category, ("#64748b", "#334155", "📋"))
        
        image_frame.setStyleSheet(f"""
            QFrame {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                    stop:0 {colors[0]}, stop:1 {colors[1]});
                border-radius: 12px 12px 0 0;
            }}
        """)
        
        # Emoji overlay
        image_layout = QVBoxLayout(image_frame)
        emoji_label = QLabel(colors[2])
        emoji_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emoji_label.setStyleSheet("font-size: 36px; background: transparent;")
        image_layout.addWidget(emoji_label)
        
        # Content area
        content = QFrame()
        content.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME.bg_card};
                border-radius: 0 0 12px 12px;
                padding: 16px;
            }}
        """)
        
        content_layout = QVBoxLayout(content)
        content_layout.setSpacing(8)
        
        # Category badge
        cat_names = {
            "environment": "🌳 البيئة",
            "education": "📚 التعليم",
            "health": "🏥 الصحة",
            "poverty": "🤝 مكافحة الفقر",
            "animals": "🐾 الحيوانات",
        }
        
        cat_label = QLabel(cat_names.get(category, category.title()))
        cat_label.setStyleSheet(f"""
            background-color: {colors[0]}30;
            color: {colors[0]};
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
        """)
        cat_label.setFixedHeight(24)
        
        # Title
        title = self.project.get("name_ar", self.project.get("name", ""))
        title_label = QLabel(title)
        title_label.setWordWrap(True)
        title_label.setStyleSheet(f"""
            font-size: 16px;
            font-weight: 700;
            color: {THEME.text_primary};
            background: transparent;
        """)
        
        # Description
        desc = self.project.get("description_ar", self.project.get("description", ""))[:80]
        if len(self.project.get("description_ar", self.project.get("description", ""))) > 80:
            desc += "..."
        desc_label = QLabel(desc)
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet(f"""
            font-size: 12px;
            color: {THEME.text_secondary};
            background: transparent;
        """)
        
        # Progress section
        goal = self.project.get("goal_amount", 0)
        raised = self.project.get("raised_amount", 0)
        progress = int((raised / goal * 100) if goal > 0 else 0)
        
        progress_bar = QProgressBar()
        progress_bar.setValue(min(progress, 100))
        progress_bar.setTextVisible(False)
        progress_bar.setFixedHeight(8)
        progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {THEME.bg_tertiary};
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, 
                    stop:0 {colors[0]}, stop:1 {colors[1]});
                border-radius: 4px;
            }}
        """)
        
        # Stats row
        stats_layout = QHBoxLayout()
        
        raised_label = QLabel(f"💰 {raised:,.0f}")
        raised_label.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {colors[0]}; background: transparent;")
        
        goal_label = QLabel(f"/ {goal:,.0f} SAR")
        goal_label.setStyleSheet(f"font-size: 12px; color: {THEME.text_muted}; background: transparent;")
        
        percent_label = QLabel(f"{progress}%")
        percent_label.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {THEME.text_primary}; background: transparent;")
        
        stats_layout.addWidget(raised_label)
        stats_layout.addWidget(goal_label)
        stats_layout.addStretch()
        stats_layout.addWidget(percent_label)
        
        content_layout.addWidget(cat_label, alignment=Qt.AlignmentFlag.AlignLeft)
        content_layout.addWidget(title_label)
        content_layout.addWidget(desc_label)
        content_layout.addWidget(progress_bar)
        content_layout.addLayout(stats_layout)
        
        layout.addWidget(image_frame)
        layout.addWidget(content)
        
        # Card shadow
        self.setStyleSheet(f"""
            CharityCard {{
                background: transparent;
                border-radius: 12px;
            }}
        """)
        
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(25)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 8)
        self.setGraphicsEffect(shadow)
    
    def enterEvent(self, event):
        self._hovered = True
        # Scale up animation could be added here
        self.update()
    
    def leaveEvent(self, event):
        self._hovered = False
        self.update()
    
    def mousePressEvent(self, event):
        self.clicked.emit(self.project)
        super().mousePressEvent(event)


# ===========================================
# Status Indicator
# ===========================================

class StatusIndicator(QWidget):
    """Animated status indicator."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._status = RobotStatus.IDLE
        self._pulse = 0
        
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(50)
        
        self.setFixedSize(20, 20)
    
    def set_status(self, status: RobotStatus):
        self._status = status
        self.update()
    
    def _animate(self):
        if self._status in [RobotStatus.LISTENING, RobotStatus.PROCESSING, RobotStatus.SPEAKING]:
            self._pulse = (self._pulse + 10) % 100
            self.update()
    
    def _get_color(self) -> str:
        colors = {
            RobotStatus.IDLE: THEME.status_idle,
            RobotStatus.LISTENING: THEME.status_listening,
            RobotStatus.PROCESSING: THEME.status_processing,
            RobotStatus.SPEAKING: THEME.status_speaking,
            RobotStatus.ERROR: THEME.status_error,
        }
        return colors.get(self._status, THEME.status_idle)
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        color = QColor(self._get_color())
        
        # Pulse glow
        if self._status in [RobotStatus.LISTENING, RobotStatus.PROCESSING, RobotStatus.SPEAKING]:
            glow = QColor(color)
            glow.setAlpha(int(30 + self._pulse * 0.5))
            painter.setBrush(glow)
            painter.setPen(Qt.PenStyle.NoPen)
            size = 16 + (self._pulse / 100) * 4
            painter.drawEllipse(int(10 - size / 2), int(10 - size / 2), int(size), int(size))
        
        # Main dot
        painter.setBrush(color)
        painter.drawEllipse(5, 5, 10, 10)


# ===========================================
# Project Manager Dialog
# ===========================================

class ProjectManagerDialog(QDialog):
    """Manage charity projects stored in booth_charities.json."""
    
    def __init__(self, recommender, on_saved: Callable[[], None], parent=None):
        super().__init__(parent)
        self._recommender = recommender
        self._on_saved = on_saved
        self._setup_ui()
        self._refresh_list()
    
    def _setup_ui(self):
        self.setWindowTitle("Manage Projects")
        self.setMinimumSize(900, 600)
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {THEME.bg_secondary};
                color: {THEME.text_primary};
            }}
            QLineEdit, QTextEdit, QComboBox, QSpinBox {{
                background-color: {THEME.bg_tertiary};
                color: {THEME.text_primary};
                border: 1px solid {THEME.bg_tertiary};
                border-radius: 8px;
                padding: 6px 8px;
                selection-background-color: {THEME.accent_primary};
            }}
            QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus {{
                border-color: {THEME.accent_primary};
            }}
            QTextEdit {{
                min-height: 80px;
            }}
        """)
        
        layout = QHBoxLayout(self)
        
        # Left list
        self._list = QListWidget()
        self._list.itemSelectionChanged.connect(self._on_select)
        layout.addWidget(self._list, 2)
        
        # Right form
        form_container = QWidget()
        form_layout = QVBoxLayout(form_container)
        
        form = QFormLayout()
        self._id = QLineEdit()
        self._name_ar = QLineEdit()
        self._name_en = QLineEdit()
        self._category = QComboBox()
        self._desc_ar = QTextEdit()
        self._desc_en = QTextEdit()
        self._goal = QSpinBox()
        self._raised = QSpinBox()
        self._priority = QSpinBox()
        self._urgency = QSpinBox()
        self._impact = QSpinBox()
        self._active = QCheckBox("Active")
        
        self._goal.setRange(0, 10_000_000)
        self._raised.setRange(0, 10_000_000)
        self._priority.setRange(1, 5)
        self._urgency.setRange(1, 5)
        self._impact.setRange(1, 5)
        
        # Category choices
        categories = self._recommender.get_categories() if self._recommender else {}
        for cat_id, info in categories.items():
            label = f"{info.get('icon', '')} {info.get('name_ar', cat_id)}"
            self._category.addItem(label, cat_id)
        
        form.addRow("ID", self._id)
        form.addRow("Name (AR)", self._name_ar)
        form.addRow("Name (EN)", self._name_en)
        form.addRow("Category", self._category)
        form.addRow("Description (AR)", self._desc_ar)
        form.addRow("Description (EN)", self._desc_en)
        form.addRow("Goal Amount", self._goal)
        form.addRow("Raised Amount", self._raised)
        form.addRow("Priority (1-5)", self._priority)
        form.addRow("Urgency (1-5)", self._urgency)
        form.addRow("Impact (1-5)", self._impact)
        form.addRow("", self._active)
        
        form_layout.addLayout(form)
        
        # Buttons
        btn_row = QHBoxLayout()
        self._new_btn = QPushButton("New")
        self._save_btn = QPushButton("Save")
        self._delete_btn = QPushButton("Delete")
        self._refresh_btn = QPushButton("Refresh")
        self._close_btn = QPushButton("Close")
        
        self._new_btn.clicked.connect(self._new_project)
        self._save_btn.clicked.connect(self._save_project)
        self._delete_btn.clicked.connect(self._delete_project)
        self._refresh_btn.clicked.connect(self._refresh_list)
        self._close_btn.clicked.connect(self.close)
        
        btn_row.addWidget(self._new_btn)
        btn_row.addWidget(self._save_btn)
        btn_row.addWidget(self._delete_btn)
        btn_row.addWidget(self._refresh_btn)
        btn_row.addStretch()
        btn_row.addWidget(self._close_btn)
        
        form_layout.addLayout(btn_row)
        
        layout.addWidget(form_container, 3)
    
    def _refresh_list(self):
        self._list.clear()
        if not self._recommender:
            return
        projects = self._recommender.get_all_projects(active_only=False)
        for p in projects:
            name = p.name_ar or p.name_en or p.id
            item = QListWidgetItem(f"{name} ({p.id})")
            item.setData(USER_ROLE, p.id)
            self._list.addItem(item)
    
    def _on_select(self):
        item = self._list.currentItem()
        if not item or not self._recommender:
            return
        project_id = item.data(USER_ROLE)
        project = self._recommender.get_project(project_id)
        if not project:
            return
        self._id.setText(project.id)
        self._name_ar.setText(project.name_ar)
        self._name_en.setText(project.name_en)
        idx = self._category.findData(project.category)
        if idx >= 0:
            self._category.setCurrentIndex(idx)
        self._desc_ar.setPlainText(project.description_ar)
        self._desc_en.setPlainText(project.description_en)
        self._goal.setValue(int(project.goal_amount))
        self._raised.setValue(int(project.raised_amount))
        self._priority.setValue(int(project.priority))
        self._urgency.setValue(int(project.urgency))
        self._impact.setValue(int(project.impact_score))
        self._active.setChecked(bool(project.is_active))
    
    def _new_project(self):
        self._list.clearSelection()
        self._id.setText(f"proj_{int(time.time())}")
        self._name_ar.clear()
        self._name_en.clear()
        self._desc_ar.clear()
        self._desc_en.clear()
        self._goal.setValue(0)
        self._raised.setValue(0)
        self._priority.setValue(3)
        self._urgency.setValue(3)
        self._impact.setValue(3)
        self._active.setChecked(True)
        if self._category.count() > 0:
            self._category.setCurrentIndex(0)
    
    def _save_project(self):
        if not self._recommender:
            return
        project_id = self._id.text().strip()
        if not project_id:
            QMessageBox.warning(self, "Missing ID", "Project ID is required.")
            return
        name_ar = self._name_ar.text().strip()
        name_en = self._name_en.text().strip()
        if not name_ar and not name_en:
            QMessageBox.warning(self, "Missing Name", "Enter at least Arabic or English name.")
            return
        category = self._category.currentData()
        
        updates = dict(
            name_ar=name_ar,
            name_en=name_en,
            category=category,
            description_ar=self._desc_ar.toPlainText().strip(),
            description_en=self._desc_en.toPlainText().strip(),
            goal_amount=float(self._goal.value()),
            raised_amount=float(self._raised.value()),
            priority=int(self._priority.value()),
            urgency=int(self._urgency.value()),
            impact_score=int(self._impact.value()),
            is_active=bool(self._active.isChecked()),
        )
        
        project = self._recommender.get_project(project_id)
        if project:
            self._recommender.update_project(project_id, **updates)
        else:
            from charity_recommender import CharityProject
            new_project = CharityProject(id=project_id, **updates)
            self._recommender.add_project(new_project)
        
        self._refresh_list()
        if self._on_saved:
            self._on_saved()
    
    def _delete_project(self):
        if not self._recommender:
            return
        project_id = self._id.text().strip()
        if not project_id:
            return
        confirm = QMessageBox.question(
            self,
            "Delete Project",
            f"Delete project '{project_id}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        if self._recommender.delete_project(project_id):
            self._refresh_list()
            self._new_project()
            if self._on_saved:
                self._on_saved()


# ===========================================
# Face Recognition Worker
# ===========================================

class FaceRecognitionWorker(QThread):
    """Capture from camera and try to recognize a face."""
    
    status_update = pyqtSignal(str)
    recognized = pyqtSignal(str, str)  # name, phone
    no_match = pyqtSignal()
    
    def __init__(self, timeout_sec: float = 8.0, parent=None):
        super().__init__(parent)
        self._timeout_sec = timeout_sec
        self._running = True
    
    def stop(self):
        self._running = False
    
    def _get_best_encoding(self, frame_rgb):
        try:
            boxes = face_recognition.face_locations(frame_rgb)
            encodings = face_recognition.face_encodings(frame_rgb, boxes)
        except Exception:
            return None
        if not encodings or not boxes:
            return None
        if len(boxes) == 1:
            return encodings[0]
        areas = [(b[2] - b[0]) * (b[1] - b[3]) for b in boxes]
        idx = max(range(len(areas)), key=lambda i: areas[i])
        return encodings[idx]
    
    def run(self):
        if not (HAS_CV2 and HAS_FACE_RECOGNITION):
            self.status_update.emit("Face recognition not available")
            self.no_match.emit()
            return
        try:
            from booth_config import CAMERA_INDEX, FACE_TOLERANCE
        except Exception:
            CAMERA_INDEX = 0
            FACE_TOLERANCE = 0.55
        try:
            from booth_data import find_face
        except Exception:
            find_face = None
        
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            self.status_update.emit("Camera not available")
            self.no_match.emit()
            return
        
        start = time.time()
        self.status_update.emit("Detecting face...")
        while self._running and (time.time() - start) < self._timeout_sec:
            ret, frame = cap.read()
            if not ret:
                continue
            frame_small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            frame_rgb = frame_small[:, :, ::-1]
            encoding = self._get_best_encoding(frame_rgb)
            if encoding is None:
                continue
            
            if find_face:
                name, phone = find_face(encoding, tolerance=FACE_TOLERANCE)
                if name:
                    self.status_update.emit(f"Recognized: {name}")
                    self.recognized.emit(name, phone or "")
                    cap.release()
                    return
            self.status_update.emit("Face detected (unknown)")
        cap.release()
        self.no_match.emit()


# ===========================================
# Conversation Worker Thread
# ===========================================

class ConversationWorker(QThread):
    """Background thread for conversation processing."""
    
    status_changed = pyqtSignal(str)
    speech_output = pyqtSignal(str)
    user_input = pyqtSignal(str)
    recommendations = pyqtSignal(list)
    phase_changed = pyqtSignal(int)
    error_occurred = pyqtSignal(str)
    conversation_ended = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = False
        self._manual_input_queue = Queue()
        self._audio_handler = None
        self._tts_engine = None
        self._use_audio_handler_tts = False
        self._use_audio_handler_stt = False
        self._charity_recommender = None
        self._last_input_source = "voice"
        self._known_name = ""
        self._known_phone = ""
    
    def initialize(self):
        """Initialize components."""
        try:
            from charity_recommender import CHARITY_RECOMMENDER
            self._charity_recommender = CHARITY_RECOMMENDER
            
            # Prefer unified audio handler for TTS/STT; fall back to pyttsx3 if needed.
            try:
                from audio_handler import AudioHandler
                self._audio_handler = AudioHandler()
                self._use_audio_handler_tts = self._audio_handler.tts_provider is not None
                self._use_audio_handler_stt = self._audio_handler.stt_provider is not None
            except Exception:
                self._audio_handler = None
                self._use_audio_handler_tts = False
                self._use_audio_handler_stt = False
            
            if not self._use_audio_handler_tts:
                try:
                    import pyttsx3
                    self._tts_engine = pyttsx3.init()
                    self._tts_engine.setProperty('rate', 150)
                    self._tts_engine.setProperty('volume', 1.0)
                except Exception:
                    self._tts_engine = None
            return True
        except Exception as e:
            self.error_occurred.emit(f"Init error: {e}")
            return False
    
    def send_manual_input(self, text: str):
        self._manual_input_queue.put(text)
    
    def set_known_visitor(self, name: str, phone: str = ""):
        self._known_name = name or ""
        self._known_phone = phone or ""
    
    def run(self):
        self._running = True
        
        if not self.initialize():
            self.conversation_ended.emit()
            return
        
        try:
            # Welcome phase
            self.phase_changed.emit(0)
            self._speak("مرحباً! أنا روبوت التبرعات الخيرية. أهلاً وسهلاً بك!")
            time.sleep(1)
            
            # Load recommendations
            if self._charity_recommender:
                recs = self._charity_recommender.get_top_recommendations(limit=5)
                self.recommendations.emit([p.to_dict() for p in recs])
            
            # Demo conversation flow
            # If known visitor, greet and skip personal questions.
            if self._known_name:
                self._speak(f"يا هلا {self._known_name}! سعيد بشوفتك مرة ثانية.")
            else:
                # Phase 1: Name
                if self._running:
                    self.phase_changed.emit(1)
                    self._speak("ما اسمك الكريم؟")
                    response = self._listen(timeout=12, max_sec_per_try=6.0)
                    if response:
                        self._process_response(response, 1)
                
                # Phase 2: Phone (collect + confirm)
                if self._running:
                    self.phase_changed.emit(2)
                    self._collect_phone()
            
            # Phase 3: Interests
            if self._running:
                self.phase_changed.emit(3)
                self._speak("ما المجالات الخيرية التي تهمك؟ التعليم، الصحة، البيئة، أو غيرها؟")
                response = self._listen(timeout=12, max_sec_per_try=6.0)
                if response:
                    self._process_response(response, 3)
            
            # Phase 4: Recommendations
            if self._running:
                self.phase_changed.emit(4)
                self._speak("بناءً على اهتماماتك، هذه أفضل المشاريع المناسبة لك!")
            
            # Goodbye
            if self._running:
                self.phase_changed.emit(5)
                self._speak("شكراً لزيارتك! جزاك الله خيراً. نتمنى لك يوماً سعيداً!")
        
        except Exception as e:
            self.error_occurred.emit(str(e))
        finally:
            self._running = False
            self.conversation_ended.emit()
    
    def _speak(self, text: str):
        """Speak text using the audio handler or pyttsx3 fallback."""
        self.speech_output.emit(text)
        self.status_changed.emit("speaking")
        
        if self._audio_handler and self._use_audio_handler_tts:
            try:
                if not self._audio_handler.speak(text, blocking=True):
                    raise RuntimeError("AudioHandler TTS failed")
            except Exception:
                self._fallback_tts(text)
        else:
            self._fallback_tts(text)
        
        self.status_changed.emit("idle")
    
    def _fallback_tts(self, text: str):
        """Fallback TTS using pyttsx3 or a timed delay."""
        if self._tts_engine:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
                return
            except Exception:
                pass
        time.sleep(len(text) * 0.05)

    def _listen(self, timeout: float = 10, max_sec_per_try: float = 3.0) -> Optional[str]:
        """Listen for input."""
        self.status_changed.emit("listening")
        
        start = time.time()
        while self._running and (time.time() - start) < timeout:
            # Check manual input first
            if not self._manual_input_queue.empty():
                text = self._manual_input_queue.get()
                self._last_input_source = "manual"
                self.user_input.emit(text)
                self.status_changed.emit("idle")
                return text
            
            # Try voice input
            if self._audio_handler and self._use_audio_handler_stt:
                try:
                    text = self._audio_handler.listen(max_sec=max_sec_per_try)
                    if text:
                        self._last_input_source = "voice"
                        self.user_input.emit(text)
                        self.status_changed.emit("idle")
                        return text
                except Exception:
                    pass
            
            time.sleep(0.1)
        
        self.status_changed.emit("idle")
        return None

    def _collect_phone(self) -> Optional[str]:
        """Collect and confirm a phone number."""
        max_attempts = 3
        attempts = 0
        retry_reason = "incomplete"
        
        while self._running and attempts < max_attempts:
            if attempts == 0:
                self._speak("لو سمحت، رقم جوالك؟")
            else:
                if retry_reason == "confirm":
                    self._speak("ما تأكدت من الرقم. ممكن تعيده؟")
                else:
                    self._speak("ما وصلني الرقم كامل. قل الأرقام بالترتيب.")
            
            response = self._listen(timeout=20, max_sec_per_try=12.0)
            attempts += 1
            
            if not response:
                retry_reason = "incomplete"
                continue
            
            phone = self._normalize_phone(response)
            digits = self._extract_digits(phone)
            if not self._is_valid_saudi_phone(digits):
                retry_reason = "incomplete"
                continue
            
            # If user typed the number, accept without confirmation.
            if self._last_input_source == "manual":
                return self._standardize_saudi_phone(digits)
            
            # Confirm by voice.
            normalized = self._standardize_saudi_phone(digits)
            spoken = self._format_phone_for_speech(normalized)
            self._speak(f"رقمك هو {spoken}. هل هذا صحيح؟")
            confirm = self._listen(timeout=8, max_sec_per_try=4.0)
            verdict = self._parse_yes_no(confirm or "")
            if verdict is True:
                return normalized
            if verdict is False:
                retry_reason = "confirm"
                continue
            
            # If confirmation wasn't clear but user repeated digits, accept if valid.
            confirm_digits = self._extract_digits(self._normalize_phone(confirm or ""))
            if self._is_valid_saudi_phone(confirm_digits):
                return self._standardize_saudi_phone(confirm_digits)
            
            retry_reason = "confirm"
        
        return None

    def _normalize_phone(self, text: str) -> str:
        """Normalize phone text to digits and leading plus."""
        import re
        t = text.strip().lower()
        # Normalize common spoken digits (Arabic + English)
        word_map = {
            "صفر": "0", "٠": "0", "zero": "0",
            "واحد": "1", "واحدة": "1", "١": "1", "one": "1",
            "اثنين": "2", "اثنان": "2", "اتنين": "2", "٢": "2", "two": "2",
            "ثلاثة": "3", "ثلاث": "3", "٣": "3", "three": "3",
            "أربعة": "4", "اربعة": "4", "أربع": "4", "٤": "4", "four": "4",
            "خمسة": "5", "خمس": "5", "خمسه": "5", "٥": "5", "five": "5",
            "ستة": "6", "ست": "6", "٦": "6", "six": "6",
            "سبعة": "7", "سبع": "7", "سبعه": "7", "٧": "7", "seven": "7",
            "ثمانية": "8", "ثمان": "8", "ثمانيه": "8", "٨": "8", "eight": "8",
            "تسعة": "9", "تسع": "9", "تسعه": "9", "٩": "9", "nine": "9",
        }
        for word, digit in word_map.items():
            t = t.replace(word, digit)
        arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        ext_arabic_digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
        t = t.translate(arabic_digits).translate(ext_arabic_digits)
        t = t.replace("plus", "+").replace("بلس", "+").replace("زائد", "+")
        t = re.sub(r"[^\d+]", "", t)
        return t

    def _extract_digits(self, text: str) -> str:
        import re
        return re.sub(r"\D", "", text or "")

    def _format_phone_for_speech(self, phone: str) -> str:
        digits = self._extract_digits(phone)
        if phone.startswith("+"):
            return "+ " + " ".join(digits)
        return " ".join(digits)

    def _is_valid_saudi_phone(self, digits: str) -> bool:
        if not digits:
            return False
        # Accept: 10 digits starting with 05, or 9 digits starting with 5,
        # or 12 digits starting with 966.
        if len(digits) == 10 and digits.startswith("05"):
            return True
        if len(digits) == 9 and digits.startswith("5"):
            return True
        if len(digits) == 12 and digits.startswith("966"):
            return True
        return False

    def _standardize_saudi_phone(self, digits: str) -> str:
        # Normalize to local 10-digit format starting with 05 when possible.
        if len(digits) == 12 and digits.startswith("966"):
            return "0" + digits[3:]
        if len(digits) == 9 and digits.startswith("5"):
            return "0" + digits
        return digits

    def _parse_yes_no(self, text: str) -> Optional[bool]:
        t = (text or "").strip().lower()
        if not t:
            return None
        yes_words = [
            "نعم", "اي", "إي", "ايه", "ايوه", "أيوه", "آه", "اه", "أجل", "اجل",
            "موافق", "تمام", "اوكي", "أوكي", "صح", "صحيح", "أكيد", "يب",
            "yes", "yeah", "yep", "ok"
        ]
        no_words = ["لا", "لأ", "لاء", "كلا", "مو", "ما أبي", "ما ودي", "no", "nope", "nah"]
        if any(w in t for w in yes_words):
            return True
        if any(w in t for w in no_words):
            return False
        return None
    
    def _process_response(self, text: str, phase: int):
        """Process user response."""
        self.status_changed.emit("processing")
        time.sleep(0.5)
        
        text_lower = text.lower()
        
        if phase == 3:  # Interests
            # Update recommendations based on interest
            if any(kw in text_lower for kw in ["تعليم", "مدرسة", "education"]):
                self._speak("اختيار ممتاز! التعليم أساس التقدم.")
            elif any(kw in text_lower for kw in ["صحة", "مستشفى", "health"]):
                self._speak("رائع! الصحة نعمة عظيمة.")
            elif any(kw in text_lower for kw in ["بيئة", "environment"]):
                self._speak("جميل! حماية البيئة مسؤولية الجميع.")
            
            if self._charity_recommender:
                try:
                    projects = self._charity_recommender.recommend_by_interest(text, limit=5)
                    if not projects:
                        projects = self._charity_recommender.get_top_recommendations(limit=5)
                    self.recommendations.emit([p.to_dict() for p in projects])
                except Exception:
                    pass
        
        self.status_changed.emit("idle")
    
    def stop(self):
        self._running = False


# ===========================================
# Main Window
# ===========================================

class BoothGUI(QMainWindow):
    """Main GUI window."""
    
    def __init__(
        self,
        window_title: str = None,
        header_text: str = None,
        subtitle_text: str = None,
        recommendations_title: str = None,
        website_url: str = None
    ):
        super().__init__()
        self._worker: Optional[ConversationWorker] = None
        self._is_running = False
        self._face_worker: Optional[FaceRecognitionWorker] = None
        self._face_enabled = False
        self._known_visitor = {"name": "", "phone": ""}
        self._window_title = window_title or "🤖 Interactive Charity Booth Robot"
        self._header_text = header_text or "🤖 Charity Booth Robot"
        self._subtitle_text = subtitle_text
        self._recommendations_title = recommendations_title or "💝 Charity Recommendations"
        self._website_url = website_url
        self._setup_ui()
        self._connect_signals()
    
    def _setup_ui(self):
        self.setWindowTitle(self._window_title)
        self.setMinimumSize(1400, 900)
        self.setStyleSheet(get_stylesheet())
        
        central = QWidget()
        central.setStyleSheet(f"background-color: {THEME.bg_primary};")
        self.setCentralWidget(central)
        
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # ===== Left Panel - Robot & Chat =====
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(16)
        
        # Header with gradient title
        header = QLabel(self._header_text)
        header.setStyleSheet(f"""
            font-size: 32px;
            font-weight: 800;
            color: {THEME.accent_primary};
            padding: 10px 0;
        """)
        left_layout.addWidget(header)
        
        if self._subtitle_text:
            subtitle = QLabel(self._subtitle_text)
            subtitle.setStyleSheet(f"font-size: 13px; color: {THEME.text_secondary};")
            left_layout.addWidget(subtitle)
        
        # Robot avatar
        avatar_container = QWidget()
        avatar_layout = QHBoxLayout(avatar_container)
        
        self._robot_avatar = RobotAvatar(size=160)
        avatar_layout.addStretch()
        avatar_layout.addWidget(self._robot_avatar)
        avatar_layout.addStretch()
        
        left_layout.addWidget(avatar_container)
        
        # Conversation progress
        self._progress = ConversationProgress()
        left_layout.addWidget(self._progress)

        # Face recognition controls
        face_group = QGroupBox("🧠 Face Recognition")
        face_layout = QVBoxLayout(face_group)
        
        self._face_status = QLabel("Status: idle")
        self._face_status.setStyleSheet(f"color: {THEME.text_secondary}; font-size: 12px;")
        
        face_btn_row = QHBoxLayout()
        self._face_toggle = QPushButton("Enable")
        self._face_detect_btn = QPushButton("Detect Face")
        self._face_detect_btn.setEnabled(False)
        
        face_btn_row.addWidget(self._face_toggle)
        face_btn_row.addWidget(self._face_detect_btn)
        
        face_layout.addWidget(self._face_status)
        face_layout.addLayout(face_btn_row)
        face_group.setMaximumHeight(140)
        left_layout.addWidget(face_group)
        
        # Control buttons
        btn_container = QWidget()
        btn_layout = QHBoxLayout(btn_container)
        btn_layout.setSpacing(16)
        
        self._start_btn = QPushButton("▶  Start Conversation")
        self._start_btn.setObjectName("startBtn")
        
        self._stop_btn = QPushButton("⏹  Stop")
        self._stop_btn.setObjectName("stopBtn")
        self._stop_btn.setEnabled(False)
        
        btn_layout.addStretch()
        btn_layout.addWidget(self._start_btn)
        btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch()
        
        left_layout.addWidget(btn_container)
        
        # Chat area
        chat_group = QGroupBox("💬 Conversation")
        chat_layout = QVBoxLayout(chat_group)
        
        # Chat scroll area
        self._chat_scroll = QScrollArea()
        self._chat_scroll.setWidgetResizable(True)
        self._chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._chat_scroll.setStyleSheet("QScrollArea { border: none; }")
        
        self._chat_container = QWidget()
        self._chat_layout = QVBoxLayout(self._chat_container)
        self._chat_layout.setSpacing(8)
        self._chat_layout.addStretch()
        
        self._chat_scroll.setWidget(self._chat_container)
        chat_layout.addWidget(self._chat_scroll)
        
        # Manual input
        input_layout = QHBoxLayout()
        
        self._manual_input = QLineEdit()
        self._manual_input.setPlaceholderText("Type a message or speak...")
        self._manual_input.setEnabled(False)
        
        self._send_btn = QPushButton("Send")
        self._send_btn.setEnabled(False)
        self._send_btn.setFixedWidth(100)
        self._send_btn.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, 
                    stop:0 {THEME.gradient_start}, stop:1 {THEME.gradient_end});
                color: white;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, 
                    stop:0 {THEME.gradient_end}, stop:1 {THEME.gradient_start});
            }}
            QPushButton:disabled {{
                background: {THEME.bg_tertiary};
                color: {THEME.text_muted};
            }}
        """)
        
        input_layout.addWidget(self._manual_input)
        input_layout.addWidget(self._send_btn)
        chat_layout.addLayout(input_layout)
        
        chat_group.setMinimumHeight(380)
        left_layout.addWidget(chat_group, stretch=2)
        
        # Status bar
        status_bar = QWidget()
        status_layout = QHBoxLayout(status_bar)
        status_layout.setContentsMargins(0, 0, 0, 0)
        
        # Status indicators
        for status_name, icon in [("Recording", "🎤"), ("Processing", "⚙️"), ("Speaking", "🔊")]:
            indicator_widget = QWidget()
            ind_layout = QHBoxLayout(indicator_widget)
            ind_layout.setContentsMargins(8, 4, 8, 4)
            ind_layout.setSpacing(6)
            
            indicator = StatusIndicator()
            setattr(self, f"_{status_name.lower()}_indicator", indicator)
            
            label = QLabel(f"{icon} {status_name}")
            label.setStyleSheet(f"font-size: 12px; color: {THEME.text_secondary};")
            
            ind_layout.addWidget(indicator)
            ind_layout.addWidget(label)
            
            indicator_widget.setStyleSheet(f"""
                background-color: {THEME.bg_secondary};
                border-radius: 8px;
            """)
            
            status_layout.addWidget(indicator_widget)
        
        status_layout.addStretch()
        left_layout.addWidget(status_bar)
        
        # ===== Right Panel - Charity Recommendations =====
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(16)
        
        # Header
        rec_header_row = QHBoxLayout()
        rec_header = QLabel(self._recommendations_title)
        rec_header.setStyleSheet(f"""
            font-size: 24px;
            font-weight: 700;
            color: {THEME.accent_tertiary};
            padding: 10px 0;
        """)
        if self._website_url:
            site_label = QLabel(f"<a href='{self._website_url}'>{self._website_url}</a>")
            site_label.setOpenExternalLinks(True)
            site_label.setStyleSheet(f"font-size: 12px; color: {THEME.text_secondary};")
        self._manage_projects_btn = QPushButton("Manage Projects")
        rec_header_row.addWidget(rec_header)
        if self._website_url:
            rec_header_row.addWidget(site_label)
        rec_header_row.addStretch()
        rec_header_row.addWidget(self._manage_projects_btn)
        right_layout.addLayout(rec_header_row)
        
        # Charity scroll area
        charity_scroll = QScrollArea()
        charity_scroll.setWidgetResizable(True)
        charity_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        self._charity_container = QWidget()
        self._charity_layout = QVBoxLayout(self._charity_container)
        self._charity_layout.setSpacing(16)
        self._charity_layout.addStretch()
        
        charity_scroll.setWidget(self._charity_container)
        right_layout.addWidget(charity_scroll, stretch=1)
        
        # Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([800, 500])
        
        main_layout.addWidget(splitter)
        
        # Load demo data
        self._load_demo_recommendations()
    
    def _connect_signals(self):
        self._start_btn.clicked.connect(self._start_conversation)
        self._stop_btn.clicked.connect(self._stop_conversation)
        self._send_btn.clicked.connect(self._send_manual_input)
        self._manual_input.returnPressed.connect(self._send_manual_input)
        self._manage_projects_btn.clicked.connect(self._open_project_manager)
        self._face_toggle.clicked.connect(self._toggle_face_recognition)
        self._face_detect_btn.clicked.connect(self._run_face_detection)
    
    def _load_demo_recommendations(self):
        """Load demo charity data."""
        projects = [
            {
                "id": 1,
                "name_ar": "بناء مدرسة في اليمن",
                "category": "education",
                "description_ar": "مشروع لبناء مدرسة ابتدائية في منطقة ريفية باليمن لتوفير التعليم لـ 500 طالب وطالبة",
                "goal_amount": 500000,
                "raised_amount": 325000,
            },
            {
                "id": 2,
                "name_ar": "علاج أطفال السرطان",
                "category": "health",
                "description_ar": "توفير العلاج الكيميائي والدعم النفسي للأطفال المصابين بالسرطان في المستشفيات الحكومية",
                "goal_amount": 300000,
                "raised_amount": 180000,
            },
            {
                "id": 3,
                "name_ar": "زراعة مليون شجرة",
                "category": "environment",
                "description_ar": "مبادرة لزراعة مليون شجرة في المناطق الجافة لمكافحة التصحر وتحسين جودة الهواء",
                "goal_amount": 200000,
                "raised_amount": 150000,
            },
            {
                "id": 4,
                "name_ar": "إطعام الأسر المحتاجة",
                "category": "poverty",
                "description_ar": "توفير وجبات غذائية يومية لـ 1000 أسرة محتاجة خلال شهر رمضان المبارك",
                "goal_amount": 150000,
                "raised_amount": 120000,
            },
            {
                "id": 5,
                "name_ar": "مأوى للحيوانات",
                "category": "animals",
                "description_ar": "إنشاء مأوى لإيواء ورعاية الحيوانات الضالة وتوفير العلاج البيطري المجاني",
                "goal_amount": 100000,
                "raised_amount": 45000,
            },
        ]
        self._update_recommendations(projects)
    
    def _update_recommendations(self, projects: list):
        """Update charity cards."""
        # Clear existing
        while self._charity_layout.count() > 1:
            item = self._charity_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        for project in projects:
            card = CharityCard(project)
            card.clicked.connect(self._on_charity_clicked)
            self._charity_layout.insertWidget(self._charity_layout.count() - 1, card)
    
    def _on_charity_clicked(self, project: dict):
        name = project.get("name_ar", "")
        self._add_chat_bubble(f"أريد معرفة المزيد عن: {name}", is_robot=False)
        
        if self._worker and self._is_running:
            self._worker.send_manual_input(f"أريد التبرع لمشروع {name}")
    
    def _add_chat_bubble(self, text: str, is_robot: bool = True):
        """Add a chat bubble."""
        timestamp = time.strftime("%H:%M")
        bubble = ChatBubble(text, is_robot, timestamp)
        self._chat_layout.insertWidget(self._chat_layout.count() - 1, bubble)
        
        # Auto-scroll
        QTimer.singleShot(100, lambda: self._chat_scroll.verticalScrollBar().setValue(
            self._chat_scroll.verticalScrollBar().maximum()
        ))
    
    def _start_conversation(self):
        self._is_running = True
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._manual_input.setEnabled(True)
        self._send_btn.setEnabled(True)
        
        # Clear chat
        while self._chat_layout.count() > 1:
            item = self._chat_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        self._progress.set_phase(0)
        self._update_status(RobotStatus.IDLE)
        
        # Start worker
        self._worker = ConversationWorker()
        self._worker.status_changed.connect(self._on_status_changed)
        self._worker.speech_output.connect(lambda t: self._add_chat_bubble(t, True))
        self._worker.user_input.connect(lambda t: self._add_chat_bubble(t, False))
        self._worker.recommendations.connect(self._update_recommendations)
        self._worker.phase_changed.connect(self._progress.set_phase)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.conversation_ended.connect(self._on_conversation_ended)
        if self._known_visitor.get("name"):
            self._worker.set_known_visitor(self._known_visitor.get("name"), self._known_visitor.get("phone", ""))
        self._worker.start()
        
        if self._face_enabled:
            self._run_face_detection()
    
    def _stop_conversation(self):
        if self._worker:
            self._worker.stop()
            self._worker.wait(2000)
            self._worker = None
        
        self._is_running = False
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._manual_input.setEnabled(False)
        self._send_btn.setEnabled(False)
        
        self._update_status(RobotStatus.IDLE)
        self._add_chat_bubble("--- Conversation ended ---", True)

    def _open_project_manager(self):
        from charity_recommender import CHARITY_RECOMMENDER
        if not hasattr(self, "_project_manager_dialog") or self._project_manager_dialog is None:
            self._project_manager_dialog = ProjectManagerDialog(
                CHARITY_RECOMMENDER,
                on_saved=self._refresh_recommendations,
                parent=self
            )
        self._project_manager_dialog.show()
        self._project_manager_dialog.raise_()
        self._project_manager_dialog.activateWindow()

    def _refresh_recommendations(self):
        try:
            from charity_recommender import CHARITY_RECOMMENDER
            projects = CHARITY_RECOMMENDER.get_top_recommendations(limit=5)
            self._update_recommendations([p.to_dict() for p in projects])
        except Exception:
            pass

    def _toggle_face_recognition(self):
        if not (HAS_CV2 and HAS_FACE_RECOGNITION):
            QMessageBox.warning(self, "Face Recognition", "face_recognition or cv2 not installed.")
            return
        self._face_enabled = not self._face_enabled
        self._face_toggle.setText("Disable" if self._face_enabled else "Enable")
        self._face_detect_btn.setEnabled(self._face_enabled)
        self._face_status.setText("Status: enabled" if self._face_enabled else "Status: disabled")
    
    def _run_face_detection(self):
        if not self._face_enabled:
            return
        if self._face_worker and self._face_worker.isRunning():
            return
        self._face_worker = FaceRecognitionWorker(timeout_sec=8.0)
        self._face_worker.status_update.connect(self._on_face_status)
        self._face_worker.recognized.connect(self._on_face_recognized)
        self._face_worker.no_match.connect(self._on_face_no_match)
        self._face_worker.start()
    
    def _on_face_status(self, message: str):
        self._face_status.setText(f"Status: {message}")
    
    def _on_face_recognized(self, name: str, phone: str):
        self._known_visitor = {"name": name, "phone": phone}
        self._face_status.setText(f"Status: recognized {name}")
        if self._worker:
            self._worker.set_known_visitor(name, phone)
    
    def _on_face_no_match(self):
        self._face_status.setText("Status: no match")
    
    def _send_manual_input(self):
        text = self._manual_input.text().strip()
        if not text:
            return
        
        self._manual_input.clear()
        self._add_chat_bubble(text, False)
        
        if self._worker:
            self._worker.send_manual_input(text)
    
    def _on_status_changed(self, status_name: str):
        status_map = {
            "idle": RobotStatus.IDLE,
            "listening": RobotStatus.LISTENING,
            "processing": RobotStatus.PROCESSING,
            "speaking": RobotStatus.SPEAKING,
            "error": RobotStatus.ERROR,
        }
        self._update_status(status_map.get(status_name, RobotStatus.IDLE))
    
    def _update_status(self, status: RobotStatus):
        self._robot_avatar.set_status(status)
        
        self._recording_indicator.set_status(
            RobotStatus.LISTENING if status == RobotStatus.LISTENING else RobotStatus.IDLE
        )
        self._processing_indicator.set_status(
            RobotStatus.PROCESSING if status == RobotStatus.PROCESSING else RobotStatus.IDLE
        )
        self._speaking_indicator.set_status(
            RobotStatus.SPEAKING if status == RobotStatus.SPEAKING else RobotStatus.IDLE
        )
    
    def _on_error(self, message: str):
        self._update_status(RobotStatus.ERROR)
        self._add_chat_bubble(f"❌ Error: {message}", True)
    
    def _on_conversation_ended(self):
        self._stop_conversation()
    
    def closeEvent(self, event):
        if self._worker:
            self._worker.stop()
            self._worker.wait(2000)
        event.accept()


# ===========================================
# Main
# ===========================================

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Charity Booth Robot")
    
    window = BoothGUI()
    window.show()
    
    sys.exit(app.exec() if PYQT_VERSION == 6 else app.exec_())


if __name__ == "__main__":
    main()
