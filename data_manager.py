"""
Data management for the Interactive Charity Booth Robot.

Features:
- SQLite database for visitor data storage
- Phone number encryption (Fernet)
- Comprehensive consent logging
- GDPR-compliant data handling with anonymization
- Configurable data retention policy (default 30 days)
- Right to erasure, data portability, and access requests
- Export functionality for follow-up contacts
- Face encoding storage with optional encryption
"""
from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Generator, Any, Tuple, Union
import threading
import warnings

import numpy as np

from config import CONFIG


# ===========================================
# Configuration
# ===========================================

DB_PATH = os.getenv("BOOTH_DB_PATH", "booth_data.db")
DATA_RETENTION_DAYS = int(os.getenv("BOOTH_DATA_RETENTION_DAYS", "30"))
ENCRYPTION_KEY = os.getenv("BOOTH_DATA_KEY")
HMAC_KEY = os.getenv("BOOTH_DATA_HMAC_KEY")
STORE_PHONE = os.getenv("BOOTH_STORE_PHONE", "1").lower() in ("1", "true", "yes")
ENCRYPT_PHONE = os.getenv("BOOTH_ENCRYPT_PHONE", "1").lower() in ("1", "true", "yes")

# Retention policy options
RETENTION_ACTION = os.getenv("BOOTH_RETENTION_ACTION", "anonymize")  # anonymize | delete
RETENTION_WARN_DAYS = int(os.getenv("BOOTH_RETENTION_WARN_DAYS", "7"))


# ===========================================
# Encryption Helper
# ===========================================

class EncryptionHelper:
    """
    Handles encryption/decryption for sensitive data.
    Uses Fernet symmetric encryption.
    """
    
    def __init__(self, key: str = None):
        self._key = key or ENCRYPTION_KEY
        self._fernet = None
        self._available = None
    
    @property
    def is_available(self) -> bool:
        """Check if encryption is available."""
        if self._available is not None:
            return self._available
        
        if not self._key:
            self._available = False
            return False
        
        try:
            from cryptography.fernet import Fernet
            # Validate key format
            Fernet(self._key.encode() if isinstance(self._key, str) else self._key)
            self._available = True
        except Exception:
            self._available = False
        
        return self._available
    
    @property
    def fernet(self):
        """Get Fernet instance."""
        if self._fernet is None and self.is_available:
            from cryptography.fernet import Fernet
            key = self._key.encode() if isinstance(self._key, str) else self._key
            self._fernet = Fernet(key)
        return self._fernet
    
    def encrypt(self, data: str) -> str:
        """
        Encrypt a string.
        Returns base64-encoded encrypted data with 'ENC:' prefix.
        """
        if not data or not self.fernet:
            return data
        
        try:
            encrypted = self.fernet.encrypt(data.encode('utf-8'))
            return f"ENC:{base64.urlsafe_b64encode(encrypted).decode('ascii')}"
        except Exception as e:
            warnings.warn(f"Encryption failed: {e}")
            return data
    
    def decrypt(self, data: str) -> str:
        """
        Decrypt a string.
        Handles 'ENC:' prefixed data.
        """
        if not data or not self.fernet:
            return data
        
        # Check if data is encrypted
        if not data.startswith("ENC:"):
            return data
        
        try:
            encrypted = base64.urlsafe_b64decode(data[4:].encode('ascii'))
            return self.fernet.decrypt(encrypted).decode('utf-8')
        except Exception as e:
            warnings.warn(f"Decryption failed: {e}")
            return data
    
    def hash_for_lookup(self, data: str) -> str:
        """
        Create a hash for lookup without storing original.
        Uses HMAC if key available, otherwise SHA256.
        """
        if not data:
            return ""
        
        if HMAC_KEY:
            return hmac.new(
                HMAC_KEY.encode(),
                data.encode(),
                hashlib.sha256
            ).hexdigest()[:32]
        
        return hashlib.sha256(data.encode()).hexdigest()[:32]
    
    @staticmethod
    def generate_key() -> str:
        """Generate a new Fernet key."""
        from cryptography.fernet import Fernet
        return Fernet.generate_key().decode()


# Global encryption helper
ENCRYPTION = EncryptionHelper()


# ===========================================
# Data Models
# ===========================================

class ConsentStatus(Enum):
    """Visitor consent status."""
    PENDING = "pending"
    GRANTED = "granted"
    DECLINED = "declined"
    WITHDRAWN = "withdrawn"


class ConsentType(Enum):
    """Types of consent."""
    DATA_COLLECTION = "data_collection"
    FACE_RECOGNITION = "face_recognition"
    PHONE_STORAGE = "phone_storage"
    EMAIL_CONTACT = "email_contact"
    MARKETING = "marketing"
    ANALYTICS = "analytics"


class GDPRAction(Enum):
    """GDPR-related actions."""
    CONSENT_GRANTED = "consent_granted"
    CONSENT_WITHDRAWN = "consent_withdrawn"
    DATA_ACCESS = "data_access"
    DATA_EXPORT = "data_export"
    DATA_RECTIFICATION = "data_rectification"
    DATA_ERASURE = "data_erasure"
    DATA_ANONYMIZATION = "data_anonymization"
    DATA_RETENTION_EXPIRED = "data_retention_expired"


@dataclass
class ConsentRecord:
    """Records a consent action."""
    id: Optional[int] = None
    visitor_id: Optional[int] = None
    consent_type: str = ConsentType.DATA_COLLECTION.value
    status: str = ConsentStatus.PENDING.value
    timestamp: Optional[str] = None
    ip_address: str = ""
    user_agent: str = ""
    consent_text: str = ""  # The text user agreed to
    method: str = "voice"  # voice | button | form
    version: str = "1.0"  # Consent form version
    notes: str = ""


@dataclass
class Visitor:
    """Represents a visitor record."""
    id: Optional[int] = None
    name: str = ""
    phone: str = ""
    phone_hash: str = ""  # For lookup when phone is encrypted
    email: str = ""
    gender: Optional[str] = None
    
    # Consent
    consent_status: str = ConsentStatus.PENDING.value
    consent_timestamp: Optional[str] = None
    consent_version: str = "1.0"
    
    # Interests
    interests: List[str] = field(default_factory=list)
    preferred_categories: List[str] = field(default_factory=list)
    
    # Face data
    face_encoding: Optional[List[float]] = None
    face_hash: Optional[str] = None
    
    # Tracking
    first_visit: Optional[str] = None
    last_visit: Optional[str] = None
    visit_count: int = 1
    
    # Donations
    total_donated: float = 0.0
    donated_projects: List[str] = field(default_factory=list)
    
    # Metadata
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    is_anonymized: bool = False
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    expires_at: Optional[str] = None
    
    def to_dict(self, encrypt_phone: bool = True) -> Dict:
        """Convert to dictionary for storage."""
        data = asdict(self)
        
        # Convert lists to JSON strings
        data['interests'] = json.dumps(data['interests'])
        data['preferred_categories'] = json.dumps(data['preferred_categories'])
        data['donated_projects'] = json.dumps(data['donated_projects'])
        data['tags'] = json.dumps(data['tags'])
        
        if data['face_encoding']:
            data['face_encoding'] = json.dumps(data['face_encoding'])
        
        # Encrypt phone if enabled
        if encrypt_phone and ENCRYPT_PHONE and data['phone']:
            data['phone_hash'] = ENCRYPTION.hash_for_lookup(data['phone'])
            data['phone'] = ENCRYPTION.encrypt(data['phone'])
        
        return data
    
    @classmethod
    def from_row(cls, row: sqlite3.Row, decrypt_phone: bool = True) -> "Visitor":
        """Create from database row."""
        data = dict(row)
        
        # Parse JSON fields
        data['interests'] = json.loads(data.get('interests') or '[]')
        data['preferred_categories'] = json.loads(data.get('preferred_categories') or '[]')
        data['donated_projects'] = json.loads(data.get('donated_projects') or '[]')
        data['tags'] = json.loads(data.get('tags') or '[]')
        
        if data.get('face_encoding'):
            data['face_encoding'] = json.loads(data['face_encoding'])
        
        # Decrypt phone if encrypted
        if decrypt_phone and data.get('phone'):
            data['phone'] = ENCRYPTION.decrypt(data['phone'])
        
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
    
    def anonymize(self) -> "Visitor":
        """Create anonymized copy."""
        return Visitor(
            id=self.id,
            name="[REDACTED]",
            phone="",
            phone_hash="",
            email="",
            gender=self.gender,
            consent_status=ConsentStatus.WITHDRAWN.value,
            interests=self.interests,
            preferred_categories=self.preferred_categories,
            face_encoding=None,
            face_hash=None,
            first_visit=self.first_visit,
            last_visit=self.last_visit,
            visit_count=self.visit_count,
            total_donated=self.total_donated,
            is_anonymized=True,
            updated_at=datetime.now().isoformat()
        )
    
    def get_portable_data(self) -> Dict:
        """
        Get data in portable format (GDPR data portability).
        Returns human-readable, decrypted data.
        """
        return {
            "personal_info": {
                "name": self.name,
                "phone": self.phone,
                "email": self.email,
                "gender": self.gender
            },
            "consent": {
                "status": self.consent_status,
                "timestamp": self.consent_timestamp,
                "version": self.consent_version
            },
            "activity": {
                "first_visit": self.first_visit,
                "last_visit": self.last_visit,
                "visit_count": self.visit_count,
                "interests": self.interests,
                "preferred_categories": self.preferred_categories
            },
            "donations": {
                "total_donated": self.total_donated,
                "projects": self.donated_projects
            },
            "metadata": {
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "expires_at": self.expires_at
            }
        }


@dataclass
class Interaction:
    """Represents a booth interaction."""
    id: Optional[int] = None
    visitor_id: Optional[int] = None
    session_id: str = ""
    timestamp: Optional[str] = None
    duration_sec: float = 0.0
    consent_given: bool = False
    interests_expressed: str = ""
    projects_shown: List[str] = field(default_factory=list)
    project_selected: Optional[str] = None
    donation_interest: bool = False
    donation_amount: float = 0.0
    follow_up_requested: bool = False
    satisfaction_rating: Optional[int] = None
    feedback_text: str = ""
    
    def to_dict(self) -> Dict:
        data = asdict(self)
        data['projects_shown'] = json.dumps(data['projects_shown'])
        return data
    
    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Interaction":
        data = dict(row)
        data['projects_shown'] = json.loads(data.get('projects_shown') or '[]')
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class FollowUpContact:
    """Contact for follow-up."""
    visitor_id: int
    name: str
    phone: str
    email: str
    interests: List[str]
    preferred_categories: List[str]
    last_visit: str
    visit_count: int
    projects_interested: List[str]
    total_donated: float
    follow_up_requested: bool


# ===========================================
# Data Retention Policy
# ===========================================

@dataclass
class RetentionPolicy:
    """Configurable data retention policy."""
    retention_days: int = 30
    warn_days: int = 7
    action: str = "anonymize"  # anonymize | delete
    
    # Per-category retention (optional overrides)
    pii_retention_days: int = 30  # Personal info
    face_retention_days: int = 30  # Face data
    interaction_retention_days: int = 90  # Interaction logs
    donation_retention_days: int = 365 * 7  # 7 years for financial
    
    # Exceptions
    keep_donors: bool = True  # Keep donor records longer
    keep_consented: bool = False  # Keep if consent still valid
    
    def get_expiry_date(self, category: str = "default") -> datetime:
        """Get expiry date for a category."""
        days_map = {
            "pii": self.pii_retention_days,
            "face": self.face_retention_days,
            "interaction": self.interaction_retention_days,
            "donation": self.donation_retention_days,
            "default": self.retention_days
        }
        days = days_map.get(category, self.retention_days)
        return datetime.now() + timedelta(days=days)
    
    def is_expired(self, expires_at: str) -> bool:
        """Check if a date is expired."""
        if not expires_at:
            return False
        try:
            expiry = datetime.fromisoformat(expires_at)
            return datetime.now() > expiry
        except Exception:
            return False
    
    def days_until_expiry(self, expires_at: str) -> int:
        """Get days until expiry."""
        if not expires_at:
            return -1
        try:
            expiry = datetime.fromisoformat(expires_at)
            delta = expiry - datetime.now()
            return max(0, delta.days)
        except Exception:
            return -1


# ===========================================
# Database Manager
# ===========================================

class DataManager:
    """
    Manages SQLite database with GDPR compliance.
    """
    
    def __init__(self, db_path: str = None, policy: RetentionPolicy = None):
        self.db_path = db_path or DB_PATH
        self.policy = policy or RetentionPolicy(
            retention_days=DATA_RETENTION_DAYS,
            warn_days=RETENTION_WARN_DAYS,
            action=RETENTION_ACTION
        )
        self._lock = threading.Lock()
        self._init_database()
    
    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Get database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def _init_database(self) -> None:
        """Initialize database schema."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Visitors table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS visitors (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        phone TEXT,
                        phone_hash TEXT,
                        email TEXT,
                        gender TEXT,
                        
                        consent_status TEXT DEFAULT 'pending',
                        consent_timestamp TEXT,
                        consent_version TEXT DEFAULT '1.0',
                        
                        interests TEXT DEFAULT '[]',
                        preferred_categories TEXT DEFAULT '[]',
                        
                        face_encoding TEXT,
                        face_hash TEXT,
                        
                        first_visit TEXT,
                        last_visit TEXT,
                        visit_count INTEGER DEFAULT 1,
                        
                        total_donated REAL DEFAULT 0,
                        donated_projects TEXT DEFAULT '[]',
                        
                        notes TEXT DEFAULT '',
                        tags TEXT DEFAULT '[]',
                        is_anonymized INTEGER DEFAULT 0,
                        
                        created_at TEXT,
                        updated_at TEXT,
                        expires_at TEXT
                    )
                """)
                
                # Consent log table (audit trail)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS consent_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        visitor_id INTEGER,
                        consent_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        ip_address TEXT,
                        user_agent TEXT,
                        consent_text TEXT,
                        method TEXT DEFAULT 'voice',
                        version TEXT DEFAULT '1.0',
                        notes TEXT,
                        FOREIGN KEY (visitor_id) REFERENCES visitors (id)
                    )
                """)
                
                # GDPR actions log (compliance audit)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS gdpr_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        visitor_id INTEGER,
                        action TEXT NOT NULL,
                        reason TEXT,
                        details TEXT,
                        performed_by TEXT DEFAULT 'system',
                        timestamp TEXT NOT NULL,
                        request_id TEXT,
                        FOREIGN KEY (visitor_id) REFERENCES visitors (id)
                    )
                """)
                
                # Interactions table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS interactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        visitor_id INTEGER,
                        session_id TEXT,
                        timestamp TEXT,
                        duration_sec REAL DEFAULT 0,
                        consent_given INTEGER DEFAULT 0,
                        interests_expressed TEXT,
                        projects_shown TEXT DEFAULT '[]',
                        project_selected TEXT,
                        donation_interest INTEGER DEFAULT 0,
                        donation_amount REAL DEFAULT 0,
                        follow_up_requested INTEGER DEFAULT 0,
                        satisfaction_rating INTEGER,
                        feedback_text TEXT DEFAULT '',
                        FOREIGN KEY (visitor_id) REFERENCES visitors (id)
                    )
                """)
                
                # Donations table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS donations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        visitor_id INTEGER,
                        project_id TEXT,
                        amount REAL,
                        timestamp TEXT,
                        payment_method TEXT,
                        transaction_ref TEXT,
                        notes TEXT,
                        FOREIGN KEY (visitor_id) REFERENCES visitors (id)
                    )
                """)
                
                # Indexes
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_visitors_phone_hash ON visitors(phone_hash)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_visitors_face_hash ON visitors(face_hash)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_visitors_expires ON visitors(expires_at)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_consent_visitor ON consent_log(visitor_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_gdpr_visitor ON gdpr_log(visitor_id)")
                
                conn.commit()
    
    # ===========================================
    # Consent Management
    # ===========================================
    
    def log_consent(
        self,
        visitor_id: int,
        consent_type: ConsentType,
        status: ConsentStatus,
        method: str = "voice",
        consent_text: str = "",
        ip_address: str = "",
        user_agent: str = "",
        version: str = "1.0",
        notes: str = ""
    ) -> int:
        """
        Log a consent action.
        
        Returns:
            Consent log ID
        """
        now = datetime.now().isoformat()
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    INSERT INTO consent_log 
                    (visitor_id, consent_type, status, timestamp, ip_address, 
                     user_agent, consent_text, method, version, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    visitor_id, consent_type.value, status.value, now,
                    ip_address, user_agent, consent_text, method, version, notes
                ))
                
                # Update visitor consent status
                cursor.execute("""
                    UPDATE visitors 
                    SET consent_status = ?, consent_timestamp = ?, 
                        consent_version = ?, updated_at = ?
                    WHERE id = ?
                """, (status.value, now, version, now, visitor_id))
                
                conn.commit()
                
                # Log GDPR action
                action = GDPRAction.CONSENT_GRANTED if status == ConsentStatus.GRANTED else GDPRAction.CONSENT_WITHDRAWN
                self._log_gdpr_action(visitor_id, action, f"Consent {status.value} via {method}")
                
                return cursor.lastrowid
    
    def get_consent_history(self, visitor_id: int) -> List[ConsentRecord]:
        """Get consent history for a visitor."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM consent_log 
                WHERE visitor_id = ? 
                ORDER BY timestamp DESC
            """, (visitor_id,))
            
            records = []
            for row in cursor.fetchall():
                records.append(ConsentRecord(
                    id=row['id'],
                    visitor_id=row['visitor_id'],
                    consent_type=row['consent_type'],
                    status=row['status'],
                    timestamp=row['timestamp'],
                    ip_address=row['ip_address'] or '',
                    user_agent=row['user_agent'] or '',
                    consent_text=row['consent_text'] or '',
                    method=row['method'] or 'voice',
                    version=row['version'] or '1.0',
                    notes=row['notes'] or ''
                ))
            
            return records
    
    def withdraw_consent(
        self,
        visitor_id: int,
        consent_types: List[ConsentType] = None,
        reason: str = "User request"
    ) -> bool:
        """
        Withdraw consent for a visitor.
        If consent_types is None, withdraws all consents.
        """
        now = datetime.now().isoformat()
        consent_types = consent_types or list(ConsentType)
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                for ct in consent_types:
                    cursor.execute("""
                        INSERT INTO consent_log 
                        (visitor_id, consent_type, status, timestamp, method, notes)
                        VALUES (?, ?, ?, ?, 'system', ?)
                    """, (visitor_id, ct.value, ConsentStatus.WITHDRAWN.value, now, reason))
                
                cursor.execute("""
                    UPDATE visitors 
                    SET consent_status = ?, consent_timestamp = ?, updated_at = ?
                    WHERE id = ?
                """, (ConsentStatus.WITHDRAWN.value, now, now, visitor_id))
                
                conn.commit()
        
        self._log_gdpr_action(visitor_id, GDPRAction.CONSENT_WITHDRAWN, reason)
        return True
    
    def has_valid_consent(
        self,
        visitor_id: int,
        consent_type: ConsentType = ConsentType.DATA_COLLECTION
    ) -> bool:
        """Check if visitor has valid consent."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT status FROM consent_log 
                WHERE visitor_id = ? AND consent_type = ?
                ORDER BY timestamp DESC LIMIT 1
            """, (visitor_id, consent_type.value))
            
            row = cursor.fetchone()
            return row and row['status'] == ConsentStatus.GRANTED.value
    
    # ===========================================
    # GDPR Compliance Methods
    # ===========================================
    
    def _log_gdpr_action(
        self,
        visitor_id: int,
        action: GDPRAction,
        reason: str = "",
        details: str = "",
        performed_by: str = "system",
        request_id: str = None
    ) -> int:
        """Log a GDPR action for audit trail."""
        now = datetime.now().isoformat()
        request_id = request_id or secrets.token_hex(8)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO gdpr_log 
                (visitor_id, action, reason, details, performed_by, timestamp, request_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (visitor_id, action.value, reason, details, performed_by, now, request_id))
            conn.commit()
            return cursor.lastrowid
    
    def handle_access_request(self, visitor_id: int) -> Dict:
        """
        Handle GDPR data access request (Article 15).
        Returns all data held about the visitor.
        """
        visitor = self.get_visitor(visitor_id)
        if not visitor:
            return {"error": "Visitor not found"}
        
        # Get all related data
        consent_history = self.get_consent_history(visitor_id)
        interactions = self.get_visitor_interactions(visitor_id)
        
        # Get GDPR log
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM gdpr_log WHERE visitor_id = ? ORDER BY timestamp DESC
            """, (visitor_id,))
            gdpr_actions = [dict(row) for row in cursor.fetchall()]
            
            cursor.execute("""
                SELECT * FROM donations WHERE visitor_id = ? ORDER BY timestamp DESC
            """, (visitor_id,))
            donations = [dict(row) for row in cursor.fetchall()]
        
        # Log this access request
        self._log_gdpr_action(visitor_id, GDPRAction.DATA_ACCESS, "Data access request")
        
        return {
            "visitor_data": visitor.get_portable_data(),
            "consent_history": [asdict(c) for c in consent_history],
            "interactions": [i.to_dict() for i in interactions],
            "donations": donations,
            "gdpr_actions": gdpr_actions,
            "generated_at": datetime.now().isoformat()
        }
    
    def handle_erasure_request(
        self,
        visitor_id: int,
        reason: str = "User request",
        hard_delete: bool = False
    ) -> Dict:
        """
        Handle GDPR right to erasure request (Article 17).
        
        Args:
            visitor_id: Visitor to erase
            reason: Reason for erasure
            hard_delete: If True, permanently delete; otherwise anonymize
            
        Returns:
            Result dictionary
        """
        visitor = self.get_visitor(visitor_id)
        if not visitor:
            return {"success": False, "error": "Visitor not found"}
        
        request_id = secrets.token_hex(8)
        
        # Check for exceptions (donation records must be kept for legal reasons)
        if visitor.total_donated > 0 and not hard_delete:
            # Keep anonymized record for financial audit
            hard_delete = False
        
        if hard_delete:
            success = self._hard_delete_visitor(visitor_id, reason, request_id)
            action = GDPRAction.DATA_ERASURE
        else:
            success = self._anonymize_visitor_data(visitor_id, reason, request_id)
            action = GDPRAction.DATA_ANONYMIZATION
        
        return {
            "success": success,
            "action": "deleted" if hard_delete else "anonymized",
            "request_id": request_id,
            "timestamp": datetime.now().isoformat()
        }
    
    def handle_portability_request(
        self,
        visitor_id: int,
        format: str = "json"
    ) -> Tuple[str, str]:
        """
        Handle GDPR data portability request (Article 20).
        
        Args:
            visitor_id: Visitor ID
            format: Export format (json | csv)
            
        Returns:
            Tuple of (file_path, content_type)
        """
        visitor = self.get_visitor(visitor_id)
        if not visitor:
            raise ValueError("Visitor not found")
        
        data = self.handle_access_request(visitor_id)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == "csv":
            output_path = f"data_export_{visitor_id}_{timestamp}.csv"
            self._export_visitor_csv(visitor, data, output_path)
            content_type = "text/csv"
        else:
            output_path = f"data_export_{visitor_id}_{timestamp}.json"
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            content_type = "application/json"
        
        self._log_gdpr_action(visitor_id, GDPRAction.DATA_EXPORT, f"Data exported as {format}")
        
        return output_path, content_type
    
    def handle_rectification_request(
        self,
        visitor_id: int,
        updates: Dict[str, Any],
        reason: str = "User request"
    ) -> bool:
        """
        Handle GDPR rectification request (Article 16).
        
        Args:
            visitor_id: Visitor ID
            updates: Fields to update
            reason: Reason for update
        """
        allowed_fields = ['name', 'phone', 'email', 'gender', 'interests', 'preferred_categories']
        
        filtered_updates = {k: v for k, v in updates.items() if k in allowed_fields}
        
        if not filtered_updates:
            return False
        
        now = datetime.now().isoformat()
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Handle phone encryption
                if 'phone' in filtered_updates and ENCRYPT_PHONE:
                    phone = filtered_updates['phone']
                    filtered_updates['phone_hash'] = ENCRYPTION.hash_for_lookup(phone)
                    filtered_updates['phone'] = ENCRYPTION.encrypt(phone)
                
                # Handle list fields
                for field in ['interests', 'preferred_categories']:
                    if field in filtered_updates:
                        filtered_updates[field] = json.dumps(filtered_updates[field])
                
                filtered_updates['updated_at'] = now
                
                set_clause = ', '.join([f"{k} = ?" for k in filtered_updates.keys()])
                values = list(filtered_updates.values()) + [visitor_id]
                
                cursor.execute(
                    f"UPDATE visitors SET {set_clause} WHERE id = ?",
                    values
                )
                conn.commit()
        
        self._log_gdpr_action(
            visitor_id,
            GDPRAction.DATA_RECTIFICATION,
            reason,
            details=json.dumps(list(filtered_updates.keys()))
        )
        
        return True
    
    def _hard_delete_visitor(
        self,
        visitor_id: int,
        reason: str,
        request_id: str
    ) -> bool:
        """Permanently delete all visitor data."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Log before deletion
                cursor.execute("""
                    INSERT INTO gdpr_log 
                    (visitor_id, action, reason, performed_by, timestamp, request_id)
                    VALUES (?, ?, ?, 'system', ?, ?)
                """, (visitor_id, GDPRAction.DATA_ERASURE.value, reason,
                      datetime.now().isoformat(), request_id))
                
                # Delete all related data
                cursor.execute("DELETE FROM interactions WHERE visitor_id = ?", (visitor_id,))
                cursor.execute("DELETE FROM consent_log WHERE visitor_id = ?", (visitor_id,))
                cursor.execute("DELETE FROM donations WHERE visitor_id = ?", (visitor_id,))
                cursor.execute("DELETE FROM visitors WHERE id = ?", (visitor_id,))
                
                conn.commit()
                return True
    
    def _anonymize_visitor_data(
        self,
        visitor_id: int,
        reason: str,
        request_id: str
    ) -> bool:
        """Anonymize visitor data while keeping statistics."""
        visitor = self.get_visitor(visitor_id)
        if not visitor:
            return False
        
        now = datetime.now().isoformat()
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Anonymize visitor
                cursor.execute("""
                    UPDATE visitors SET
                        name = '[REDACTED]',
                        phone = '',
                        phone_hash = '',
                        email = '',
                        face_encoding = NULL,
                        face_hash = NULL,
                        consent_status = ?,
                        is_anonymized = 1,
                        updated_at = ?
                    WHERE id = ?
                """, (ConsentStatus.WITHDRAWN.value, now, visitor_id))
                
                # Anonymize interaction details
                cursor.execute("""
                    UPDATE interactions SET
                        interests_expressed = '[REDACTED]',
                        feedback_text = ''
                    WHERE visitor_id = ?
                """, (visitor_id,))
                
                conn.commit()
        
        self._log_gdpr_action(visitor_id, GDPRAction.DATA_ANONYMIZATION, reason,
                             request_id=request_id)
        return True
    
    def _export_visitor_csv(self, visitor: Visitor, data: Dict, output_path: str) -> None:
        """Export visitor data to CSV."""
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Personal data
            writer.writerow(["=== Personal Information ==="])
            writer.writerow(["Name", visitor.name])
            writer.writerow(["Phone", visitor.phone])
            writer.writerow(["Email", visitor.email])
            writer.writerow(["Gender", visitor.gender])
            writer.writerow([])
            
            # Activity
            writer.writerow(["=== Activity ==="])
            writer.writerow(["First Visit", visitor.first_visit])
            writer.writerow(["Last Visit", visitor.last_visit])
            writer.writerow(["Visit Count", visitor.visit_count])
            writer.writerow(["Interests", "; ".join(visitor.interests)])
            writer.writerow([])
            
            # Interactions
            writer.writerow(["=== Interactions ==="])
            writer.writerow(["Date", "Duration", "Project Selected", "Follow-up"])
            for i in data.get('interactions', []):
                writer.writerow([
                    i.get('timestamp', ''),
                    i.get('duration_sec', 0),
                    i.get('project_selected', ''),
                    'Yes' if i.get('follow_up_requested') else 'No'
                ])
    
    # ===========================================
    # Data Retention Policy Implementation
    # ===========================================
    
    def apply_retention_policy(self) -> Dict[str, int]:
        """
        Apply data retention policy to all data.
        
        Returns:
            Statistics of actions taken
        """
        stats = {
            "anonymized": 0,
            "deleted": 0,
            "warnings_sent": 0,
            "interactions_cleaned": 0
        }
        
        now = datetime.now()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Find expired visitors
            cursor.execute("""
                SELECT id, total_donated FROM visitors 
                WHERE expires_at < ? AND is_anonymized = 0
            """, (now.isoformat(),))
            
            expired_visitors = cursor.fetchall()
        
        for row in expired_visitors:
            visitor_id = row['id']
            has_donations = row['total_donated'] > 0
            
            # Check policy exceptions
            if has_donations and self.policy.keep_donors:
                # Extend retention for donors
                new_expiry = self.policy.get_expiry_date("donation")
                self._extend_retention(visitor_id, new_expiry)
                continue
            
            if self.policy.action == "delete" and not has_donations:
                if self._hard_delete_visitor(visitor_id, "Data retention policy", secrets.token_hex(8)):
                    stats["deleted"] += 1
            else:
                if self._anonymize_visitor_data(visitor_id, "Data retention policy", secrets.token_hex(8)):
                    stats["anonymized"] += 1
        
        # Clean old interactions for anonymized visitors
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                interaction_cutoff = (now - timedelta(days=self.policy.interaction_retention_days)).isoformat()
                cursor.execute("""
                    DELETE FROM interactions 
                    WHERE timestamp < ? AND visitor_id IN (
                        SELECT id FROM visitors WHERE is_anonymized = 1
                    )
                """, (interaction_cutoff,))
                stats["interactions_cleaned"] = cursor.rowcount
                
                conn.commit()
        
        return stats
    
    def get_expiring_soon(self, days: int = None) -> List[Visitor]:
        """Get visitors expiring within specified days."""
        days = days or self.policy.warn_days
        cutoff = (datetime.now() + timedelta(days=days)).isoformat()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM visitors 
                WHERE expires_at < ? AND is_anonymized = 0
                ORDER BY expires_at ASC
            """, (cutoff,))
            
            return [Visitor.from_row(row) for row in cursor.fetchall()]
    
    def _extend_retention(self, visitor_id: int, new_expiry: datetime) -> None:
        """Extend retention period for a visitor."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE visitors SET expires_at = ?, updated_at = ?
                    WHERE id = ?
                """, (new_expiry.isoformat(), datetime.now().isoformat(), visitor_id))
                conn.commit()
    
    def schedule_retention_check(self, interval_hours: int = 24) -> threading.Timer:
        """Schedule automatic retention policy check."""
        def run_check():
            stats = self.apply_retention_policy()
            print(f"[DataManager] Retention policy applied: {stats}")
            self.schedule_retention_check(interval_hours)
        
        timer = threading.Timer(interval_hours * 3600, run_check)
        timer.daemon = True
        timer.start()
        return timer
    
    # ===========================================
    # Visitor CRUD Operations
    # ===========================================
    
    def save_visitor(self, visitor: Visitor) -> int:
        """Save visitor to database."""
        now = datetime.now().isoformat()
        expires = self.policy.get_expiry_date().isoformat()
        
        visitor.created_at = visitor.created_at or now
        visitor.updated_at = now
        visitor.first_visit = visitor.first_visit or now
        visitor.last_visit = now
        visitor.expires_at = expires
        
        # Generate face hash
        if visitor.face_encoding and not visitor.face_hash:
            visitor.face_hash = self._hash_face_encoding(visitor.face_encoding)
        
        data = visitor.to_dict(encrypt_phone=ENCRYPT_PHONE)
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                if visitor.id:
                    columns = [f"{k} = ?" for k in data.keys() if k != 'id']
                    values = [v for k, v in data.items() if k != 'id'] + [visitor.id]
                    cursor.execute(
                        f"UPDATE visitors SET {', '.join(columns)} WHERE id = ?",
                        values
                    )
                else:
                    del data['id']
                    columns = ', '.join(data.keys())
                    placeholders = ', '.join(['?' for _ in data])
                    cursor.execute(
                        f"INSERT INTO visitors ({columns}) VALUES ({placeholders})",
                        list(data.values())
                    )
                    visitor.id = cursor.lastrowid
                
                conn.commit()
                return visitor.id
    
    def get_visitor(self, visitor_id: int) -> Optional[Visitor]:
        """Get visitor by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM visitors WHERE id = ?", (visitor_id,))
            row = cursor.fetchone()
            return Visitor.from_row(row) if row else None
    
    def get_visitor_by_phone(self, phone: str) -> Optional[Visitor]:
        """Get visitor by phone number."""
        # Use hash for lookup
        phone_hash = ENCRYPTION.hash_for_lookup(phone)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM visitors 
                WHERE phone_hash = ? AND is_anonymized = 0
            """, (phone_hash,))
            row = cursor.fetchone()
            return Visitor.from_row(row) if row else None
    
    def get_visitor_by_face(
        self,
        face_encoding: List[float],
        tolerance: float = 0.55
    ) -> Optional[Visitor]:
        """Find visitor by face encoding."""
        face_hash = self._hash_face_encoding(face_encoding)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Try hash match first
            cursor.execute("""
                SELECT * FROM visitors 
                WHERE face_hash = ? AND is_anonymized = 0
            """, (face_hash,))
            row = cursor.fetchone()
            if row:
                return Visitor.from_row(row)
            
            # Fall back to distance matching
            cursor.execute("""
                SELECT * FROM visitors 
                WHERE face_encoding IS NOT NULL AND is_anonymized = 0
            """)
            
            target = np.array(face_encoding)
            
            for row in cursor.fetchall():
                visitor = Visitor.from_row(row)
                if visitor.face_encoding:
                    stored = np.array(visitor.face_encoding)
                    distance = np.linalg.norm(stored - target)
                    if distance <= tolerance:
                        return visitor
        
        return None
    
    def get_all_visitors(
        self,
        include_anonymized: bool = False,
        limit: int = None,
        offset: int = 0
    ) -> List[Visitor]:
        """Get all visitors."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = "SELECT * FROM visitors"
            params = []
            
            if not include_anonymized:
                query += " WHERE is_anonymized = 0"
            
            query += " ORDER BY last_visit DESC"
            
            if limit:
                query += " LIMIT ? OFFSET ?"
                params.extend([limit, offset])
            
            cursor.execute(query, params)
            return [Visitor.from_row(row) for row in cursor.fetchall()]
    
    def update_visitor_visit(self, visitor_id: int) -> None:
        """Update last visit and increment count."""
        now = datetime.now().isoformat()
        expires = self.policy.get_expiry_date().isoformat()
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE visitors 
                    SET last_visit = ?, visit_count = visit_count + 1,
                        updated_at = ?, expires_at = ?
                    WHERE id = ?
                """, (now, now, expires, visitor_id))
                conn.commit()
    
    def log_interaction(self, interaction: Interaction) -> int:
        """Log a booth interaction."""
        interaction.timestamp = interaction.timestamp or datetime.now().isoformat()
        data = interaction.to_dict()
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                del data['id']
                columns = ', '.join(data.keys())
                placeholders = ', '.join(['?' for _ in data])
                cursor.execute(
                    f"INSERT INTO interactions ({columns}) VALUES ({placeholders})",
                    list(data.values())
                )
                conn.commit()
                return cursor.lastrowid
    
    def get_visitor_interactions(self, visitor_id: int, limit: int = None) -> List[Interaction]:
        """Get interactions for a visitor."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = "SELECT * FROM interactions WHERE visitor_id = ? ORDER BY timestamp DESC"
            params = [visitor_id]
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            
            cursor.execute(query, params)
            return [Interaction.from_row(row) for row in cursor.fetchall()]
    
    def _hash_face_encoding(self, encoding: List[float]) -> str:
        """Create hash of face encoding."""
        quantized = [round(x, 4) for x in encoding]
        data = json.dumps(quantized).encode()
        return hashlib.sha256(data).hexdigest()[:32]
    
    # ===========================================
    # Export Functions
    # ===========================================
    
    def get_follow_up_contacts(
        self,
        min_visits: int = 1,
        interests: List[str] = None,
        categories: List[str] = None,
        follow_up_only: bool = False
    ) -> List[FollowUpContact]:
        """Get contacts for follow-up."""
        contacts = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = """
                SELECT v.*, 
                    (SELECT GROUP_CONCAT(DISTINCT project_selected)
                     FROM interactions 
                     WHERE visitor_id = v.id AND project_selected IS NOT NULL) as projects_interested,
                    (SELECT MAX(follow_up_requested)
                     FROM interactions 
                     WHERE visitor_id = v.id) as any_follow_up
                FROM visitors v
                WHERE v.is_anonymized = 0 
                    AND v.consent_status = 'granted'
                    AND v.visit_count >= ?
            """
            params = [min_visits]
            
            if follow_up_only:
                query += """ AND EXISTS (
                    SELECT 1 FROM interactions 
                    WHERE visitor_id = v.id AND follow_up_requested = 1
                )"""
            
            cursor.execute(query, params)
            
            for row in cursor.fetchall():
                visitor = Visitor.from_row(row)
                
                if interests and not any(i in visitor.interests for i in interests):
                    continue
                if categories and not any(c in visitor.preferred_categories for c in categories):
                    continue
                
                projects = row['projects_interested'].split(',') if row['projects_interested'] else []
                
                contact = FollowUpContact(
                    visitor_id=visitor.id,
                    name=visitor.name,
                    phone=visitor.phone,
                    email=visitor.email,
                    interests=visitor.interests,
                    preferred_categories=visitor.preferred_categories,
                    last_visit=visitor.last_visit,
                    visit_count=visitor.visit_count,
                    projects_interested=projects,
                    total_donated=visitor.total_donated,
                    follow_up_requested=bool(row['any_follow_up'])
                )
                contacts.append(contact)
        
        return contacts
    
    def export_contacts_csv(self, output_path: str, **filter_kwargs) -> str:
        """Export contacts to CSV."""
        contacts = self.get_follow_up_contacts(**filter_kwargs)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'ID', 'Name', 'Phone', 'Email', 'Interests', 'Categories',
                'Last Visit', 'Visit Count', 'Projects', 'Total Donated', 'Follow-up'
            ])
            
            for c in contacts:
                writer.writerow([
                    c.visitor_id, c.name, c.phone, c.email,
                    '; '.join(c.interests), '; '.join(c.preferred_categories),
                    c.last_visit, c.visit_count, '; '.join(c.projects_interested),
                    c.total_donated, 'Yes' if c.follow_up_requested else 'No'
                ])
        
        return output_path
    
    # ===========================================
    # Statistics
    # ===========================================
    
    def get_statistics(self) -> Dict:
        """Get database statistics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            cursor.execute("SELECT COUNT(*) FROM visitors WHERE is_anonymized = 0")
            stats['total_visitors'] = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM visitors WHERE is_anonymized = 1")
            stats['anonymized_visitors'] = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM visitors WHERE visit_count > 1 AND is_anonymized = 0")
            stats['returning_visitors'] = cursor.fetchone()[0]
            
            cursor.execute("""
                SELECT consent_status, COUNT(*) FROM visitors GROUP BY consent_status
            """)
            stats['consent_breakdown'] = dict(cursor.fetchall())
            
            cursor.execute("SELECT COUNT(*) FROM interactions")
            stats['total_interactions'] = cursor.fetchone()[0]
            
            cursor.execute("SELECT AVG(duration_sec) FROM interactions")
            stats['avg_interaction_duration'] = round(cursor.fetchone()[0] or 0, 1)
            
            cursor.execute("SELECT COUNT(*) FROM consent_log")
            stats['total_consent_records'] = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM gdpr_log")
            stats['total_gdpr_actions'] = cursor.fetchone()[0]
            
            soon = (datetime.now() + timedelta(days=self.policy.warn_days)).isoformat()
            cursor.execute("""
                SELECT COUNT(*) FROM visitors WHERE expires_at < ? AND is_anonymized = 0
            """, (soon,))
            stats['expiring_soon'] = cursor.fetchone()[0]
            
            return stats


# ===========================================
# Legacy Face Data Manager
# ===========================================

class FaceDataManager:
    """Legacy face data manager for JSON storage."""
    
    def __init__(self, json_path: str = None):
        self.json_path = json_path or os.getenv("BOOTH_FACES_PATH", "booth_known_faces.json")
    
    def load_faces(self) -> List[Dict]:
        """Load faces from JSON."""
        if not os.path.exists(self.json_path):
            return []
        
        try:
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict) and 'payload' in data:
                payload = base64.b64decode(data['payload'].encode())
                if data.get('enc') and ENCRYPTION.is_available:
                    payload = ENCRYPTION.fernet.decrypt(payload)
                data = json.loads(payload.decode())
            
            return data
        except Exception:
            return []
    
    def save_faces(self, entries: List[Dict]) -> None:
        """Save faces to JSON."""
        to_save = []
        for e in entries:
            enc = e.get('encoding')
            to_save.append({
                'encoding': enc.tolist() if hasattr(enc, 'tolist') else enc,
                'name': e.get('name', ''),
                'phone': e.get('phone') if STORE_PHONE else None
            })
        
        payload = json.dumps(to_save, ensure_ascii=True).encode()
        
        encrypted = False
        if ENCRYPTION.is_available:
            payload = ENCRYPTION.fernet.encrypt(payload)
            encrypted = True
        
        wrapper = {
            'v': 1,
            'enc': encrypted,
            'payload': base64.b64encode(payload).decode()
        }
        
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump(wrapper, f, ensure_ascii=True)
    
    def add_face(self, encoding, name: str, phone: str = None) -> None:
        """Add a face."""
        entries = self.load_faces()
        entries.append({'encoding': encoding, 'name': name, 'phone': phone})
        self.save_faces(entries)
    
    def find_face(self, encoding, tolerance: float = 0.55) -> Tuple[Optional[str], Optional[str]]:
        """Find face by encoding."""
        entries = self.load_faces()
        if not entries:
            return None, None
        
        target = np.array(encoding)
        
        for entry in entries:
            stored = entry.get('encoding')
            if stored:
                stored = np.array(stored)
                if np.linalg.norm(stored - target) <= tolerance:
                    return entry.get('name'), entry.get('phone')
        
        return None, None


# ===========================================
# Global Instances
# ===========================================

DATABASE = DataManager()
FACE_DATA = FaceDataManager()


# ===========================================
# CLI Demo
# ===========================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Data Manager - GDPR Compliant Demo")
    print("=" * 60)
    
    db = DATABASE
    
    # Check encryption
    print(f"\n🔐 Encryption available: {ENCRYPTION.is_available}")
    if not ENCRYPTION.is_available:
        print("   Generate key with: python -c \"from data_manager import EncryptionHelper; print(EncryptionHelper.generate_key())\"")
    
    # Statistics
    stats = db.get_statistics()
    print("\n📊 Database Statistics:")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    # Demo GDPR features
    print("\n--- GDPR Demo ---")
    
    # Create test visitor
    visitor = Visitor(
        name="Test User",
        phone="+966501234567",
        email="test@example.com",
        consent_status=ConsentStatus.GRANTED.value,
        interests=["education"]
    )
    
    visitor_id = db.save_visitor(visitor)
    print(f"✓ Created visitor ID: {visitor_id}")
    
    # Log consent
    db.log_consent(
        visitor_id,
        ConsentType.DATA_COLLECTION,
        ConsentStatus.GRANTED,
        method="voice",
        consent_text="I agree to data collection"
    )
    print("✓ Logged consent")
    
    # Data access request
    access_data = db.handle_access_request(visitor_id)
    print(f"✓ Access request: {len(access_data)} sections")
    
    # Data portability
    export_path, _ = db.handle_portability_request(visitor_id, "json")
    print(f"✓ Exported to: {export_path}")
    
    # Rectification
    db.handle_rectification_request(visitor_id, {"name": "Updated Name"})
    print("✓ Rectification applied")
    
    # Erasure (anonymize)
    result = db.handle_erasure_request(visitor_id, hard_delete=False)
    print(f"✓ Erasure: {result}")
    
    # Retention policy
    retention_stats = db.apply_retention_policy()
    print(f"✓ Retention policy: {retention_stats}")
    
    print("\n" + "=" * 60)
