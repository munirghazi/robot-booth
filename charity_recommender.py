"""
Charity Recommendation Engine for the Interactive Booth Robot.
Contains 20+ charity projects across multiple categories with intelligent
matching and scoring based on user preferences.
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Tuple
from collections import defaultdict

from config import CONFIG


# ===========================================
# Categories
# ===========================================

class Category(Enum):
    """Charity project categories."""
    ENVIRONMENT = "environment"
    EDUCATION = "education"
    HEALTH = "health"
    POVERTY = "poverty"
    ANIMALS = "animals"


# Category metadata with keywords for matching
CATEGORY_INFO: Dict[str, Dict] = {
    Category.ENVIRONMENT.value: {
        "name_ar": "البيئة",
        "name_en": "Environment",
        "icon": "🌳",
        "keywords_ar": [
            "بيئة", "شجرة", "أشجار", "تشجير", "غابة", "نظافة", "تلوث",
            "إعادة تدوير", "مناخ", "طبيعة", "أخضر", "كوكب", "محيط",
            "بحر", "ماء", "هواء", "طاقة", "شمسية", "متجددة"
        ],
        "keywords_en": [
            "environment", "tree", "trees", "planting", "forest", "clean",
            "pollution", "recycle", "climate", "nature", "green", "planet",
            "ocean", "sea", "water", "air", "energy", "solar", "renewable"
        ],
        "description_ar": "مشاريع حماية البيئة والحفاظ على الطبيعة",
        "description_en": "Environmental protection and nature conservation projects"
    },
    Category.EDUCATION.value: {
        "name_ar": "التعليم",
        "name_en": "Education",
        "icon": "📚",
        "keywords_ar": [
            "تعليم", "مدرسة", "مدارس", "طلاب", "طالب", "دراسة", "جامعة",
            "منحة", "منح", "كتب", "كتاب", "تدريب", "معلم", "أستاذ",
            "فصل", "صف", "تعلم", "معرفة", "ثقافة", "محو أمية"
        ],
        "keywords_en": [
            "education", "school", "schools", "students", "student", "study",
            "university", "scholarship", "books", "book", "training", "teacher",
            "professor", "class", "learn", "knowledge", "culture", "literacy"
        ],
        "description_ar": "مشاريع دعم التعليم ومساعدة الطلاب",
        "description_en": "Education support and student assistance projects"
    },
    Category.HEALTH.value: {
        "name_ar": "الصحة",
        "name_en": "Health",
        "icon": "🏥",
        "keywords_ar": [
            "صحة", "مستشفى", "مستشفيات", "علاج", "طبي", "طبية", "دواء",
            "أدوية", "مرضى", "مريض", "عملية", "جراحة", "طبيب", "ممرض",
            "رعاية", "إسعاف", "سرطان", "قلب", "كلى", "عيون"
        ],
        "keywords_en": [
            "health", "hospital", "hospitals", "treatment", "medical", "medicine",
            "medication", "patients", "patient", "surgery", "operation", "doctor",
            "nurse", "care", "emergency", "cancer", "heart", "kidney", "eyes"
        ],
        "description_ar": "مشاريع الرعاية الصحية وعلاج المرضى",
        "description_en": "Healthcare and patient treatment projects"
    },
    Category.POVERTY.value: {
        "name_ar": "مكافحة الفقر",
        "name_en": "Poverty Relief",
        "icon": "🤝",
        "keywords_ar": [
            "فقر", "فقراء", "محتاج", "محتاجين", "مساعدة", "إعانة", "سكن",
            "مسكن", "بيت", "طعام", "غذاء", "كسوة", "ملابس", "أرملة",
            "أيتام", "يتيم", "كفالة", "زكاة", "صدقة", "تبرع"
        ],
        "keywords_en": [
            "poverty", "poor", "needy", "help", "aid", "housing", "home",
            "house", "food", "nutrition", "clothing", "clothes", "widow",
            "orphans", "orphan", "sponsorship", "zakat", "charity", "donation"
        ],
        "description_ar": "مشاريع مساعدة الفقراء والمحتاجين",
        "description_en": "Poverty relief and assistance projects"
    },
    Category.ANIMALS.value: {
        "name_ar": "رعاية الحيوانات",
        "name_en": "Animal Welfare",
        "icon": "🐾",
        "keywords_ar": [
            "حيوان", "حيوانات", "قطط", "قط", "كلاب", "كلب", "طيور",
            "حماية", "رعاية", "ملجأ", "بيطري", "إنقاذ", "تبني",
            "بري", "برية", "محمية", "انقراض", "ضال", "مشرد"
        ],
        "keywords_en": [
            "animal", "animals", "cats", "cat", "dogs", "dog", "birds",
            "protection", "care", "shelter", "veterinary", "rescue", "adopt",
            "wild", "wildlife", "reserve", "extinction", "stray", "homeless"
        ],
        "description_ar": "مشاريع حماية ورعاية الحيوانات",
        "description_en": "Animal protection and welfare projects"
    }
}


# ===========================================
# Charity Project Model
# ===========================================

@dataclass
class CharityProject:
    """Represents a charity project."""
    id: str
    name_ar: str
    name_en: str
    category: str
    description_ar: str
    description_en: str
    goal_amount: float = 0.0
    raised_amount: float = 0.0
    donation_link: str = ""
    is_active: bool = True
    priority: int = 1  # 1-5, higher = more important
    urgency: int = 1   # 1-5, higher = more urgent
    impact_score: int = 3  # 1-5, estimated impact
    tags: List[str] = field(default_factory=list)
    location: str = ""
    beneficiaries: int = 0
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    
    @property
    def progress_percent(self) -> float:
        """Get donation progress percentage."""
        if self.goal_amount <= 0:
            return 0.0
        return min(100.0, (self.raised_amount / self.goal_amount) * 100)
    
    @property
    def remaining_amount(self) -> float:
        """Get remaining amount to reach goal."""
        return max(0, self.goal_amount - self.raised_amount)
    
    @property
    def is_near_goal(self) -> bool:
        """Check if project is close to reaching its goal (>70%)."""
        return self.progress_percent >= 70
    
    @property
    def composite_score(self) -> float:
        """Calculate composite score for ranking."""
        return (self.priority * 0.4) + (self.urgency * 0.3) + (self.impact_score * 0.3)
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "CharityProject":
        valid_fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid_fields)


# ===========================================
# Default Projects (20+ projects)
# ===========================================

DEFAULT_PROJECTS: List[CharityProject] = [
    # ============= ENVIRONMENT (5 projects) =============
    CharityProject(
        id="env_001",
        name_ar="مبادرة تشجير المدن",
        name_en="Urban Tree Planting Initiative",
        category=Category.ENVIRONMENT.value,
        description_ar="زراعة 10,000 شجرة في المدن الكبرى لتحسين جودة الهواء وتقليل التلوث وتجميل البيئة الحضرية.",
        description_en="Planting 10,000 trees in major cities to improve air quality, reduce pollution, and beautify urban environments.",
        goal_amount=150000,
        raised_amount=87000,
        priority=3,
        urgency=4,
        impact_score=4,
        tags=["trees", "urban", "air quality", "green"],
        location="المدن الرئيسية",
        beneficiaries=500000
    ),
    CharityProject(
        id="env_002",
        name_ar="تنظيف الشواطئ والمحيطات",
        name_en="Beach and Ocean Cleanup",
        category=Category.ENVIRONMENT.value,
        description_ar="حملة شاملة لتنظيف الشواطئ من البلاستيك والنفايات وحماية الحياة البحرية.",
        description_en="Comprehensive campaign to clean beaches from plastic and waste, protecting marine life.",
        goal_amount=80000,
        raised_amount=45000,
        priority=4,
        urgency=5,
        impact_score=4,
        tags=["ocean", "beach", "plastic", "marine"],
        location="الساحل الشرقي",
        beneficiaries=100000
    ),
    CharityProject(
        id="env_003",
        name_ar="الطاقة الشمسية للقرى",
        name_en="Solar Energy for Villages",
        category=Category.ENVIRONMENT.value,
        description_ar="تركيب ألواح شمسية في 50 قرية نائية لتوفير طاقة نظيفة ومستدامة.",
        description_en="Installing solar panels in 50 remote villages to provide clean, sustainable energy.",
        goal_amount=300000,
        raised_amount=120000,
        priority=4,
        urgency=3,
        impact_score=5,
        tags=["solar", "energy", "villages", "sustainable"],
        location="القرى النائية",
        beneficiaries=25000
    ),
    CharityProject(
        id="env_004",
        name_ar="إعادة تدوير النفايات",
        name_en="Waste Recycling Program",
        category=Category.ENVIRONMENT.value,
        description_ar="إنشاء مراكز لإعادة التدوير وتوعية المجتمع بأهمية فرز النفايات.",
        description_en="Establishing recycling centers and educating communities about waste sorting.",
        goal_amount=200000,
        raised_amount=95000,
        priority=3,
        urgency=3,
        impact_score=4,
        tags=["recycle", "waste", "community", "awareness"],
        location="المناطق الحضرية",
        beneficiaries=200000
    ),
    CharityProject(
        id="env_005",
        name_ar="حماية الغابات",
        name_en="Forest Conservation",
        category=Category.ENVIRONMENT.value,
        description_ar="حماية 1000 هكتار من الغابات من القطع الجائر وإعادة تأهيل المناطق المتضررة.",
        description_en="Protecting 1000 hectares of forest from illegal logging and rehabilitating damaged areas.",
        goal_amount=250000,
        raised_amount=180000,
        priority=5,
        urgency=4,
        impact_score=5,
        tags=["forest", "conservation", "wildlife", "trees"],
        location="المناطق الجبلية",
        beneficiaries=50000
    ),
    
    # ============= EDUCATION (5 projects) =============
    CharityProject(
        id="edu_001",
        name_ar="منح دراسية للطلاب المتفوقين",
        name_en="Scholarships for Outstanding Students",
        category=Category.EDUCATION.value,
        description_ar="توفير منح دراسية كاملة لـ 100 طالب متفوق من الأسر المحتاجة لإكمال تعليمهم الجامعي.",
        description_en="Providing full scholarships for 100 outstanding students from needy families to complete university.",
        goal_amount=500000,
        raised_amount=320000,
        priority=5,
        urgency=4,
        impact_score=5,
        tags=["scholarship", "university", "students", "excellence"],
        location="جميع المناطق",
        beneficiaries=100
    ),
    CharityProject(
        id="edu_002",
        name_ar="بناء مدارس في القرى النائية",
        name_en="Building Schools in Remote Villages",
        category=Category.EDUCATION.value,
        description_ar="بناء 5 مدارس حديثة في القرى النائية التي يضطر أطفالها للسفر ساعات للتعليم.",
        description_en="Building 5 modern schools in remote villages where children travel hours for education.",
        goal_amount=1000000,
        raised_amount=650000,
        priority=5,
        urgency=5,
        impact_score=5,
        tags=["school", "building", "rural", "children"],
        location="القرى النائية",
        beneficiaries=2500
    ),
    CharityProject(
        id="edu_003",
        name_ar="مختبرات علوم للمدارس",
        name_en="Science Labs for Schools",
        category=Category.EDUCATION.value,
        description_ar="تجهيز 20 مدرسة بمختبرات علوم حديثة لتحسين جودة التعليم العلمي.",
        description_en="Equipping 20 schools with modern science labs to improve scientific education quality.",
        goal_amount=400000,
        raised_amount=180000,
        priority=4,
        urgency=3,
        impact_score=4,
        tags=["science", "labs", "schools", "technology"],
        location="المدارس الحكومية",
        beneficiaries=10000
    ),
    CharityProject(
        id="edu_004",
        name_ar="محو الأمية للكبار",
        name_en="Adult Literacy Program",
        category=Category.EDUCATION.value,
        description_ar="برنامج لتعليم القراءة والكتابة لـ 500 شخص بالغ لم تتح لهم فرصة التعليم.",
        description_en="Teaching 500 adults who never had the opportunity to learn reading and writing.",
        goal_amount=120000,
        raised_amount=75000,
        priority=4,
        urgency=3,
        impact_score=4,
        tags=["literacy", "adults", "reading", "writing"],
        location="المناطق الريفية",
        beneficiaries=500
    ),
    CharityProject(
        id="edu_005",
        name_ar="أجهزة لوحية للطلاب",
        name_en="Tablets for Students",
        category=Category.EDUCATION.value,
        description_ar="توفير 1000 جهاز لوحي للطلاب المحتاجين لدعم التعليم الإلكتروني.",
        description_en="Providing 1000 tablets to students in need to support e-learning.",
        goal_amount=200000,
        raised_amount=140000,
        priority=3,
        urgency=4,
        impact_score=4,
        tags=["tablets", "technology", "e-learning", "digital"],
        location="المدارس العامة",
        beneficiaries=1000
    ),
    
    # ============= HEALTH (5 projects) =============
    CharityProject(
        id="health_001",
        name_ar="علاج أطفال السرطان",
        name_en="Cancer Treatment for Children",
        category=Category.HEALTH.value,
        description_ar="تغطية تكاليف علاج 50 طفلاً مصاباً بالسرطان من الأسر غير القادرة على تحمل التكاليف.",
        description_en="Covering treatment costs for 50 children with cancer from families unable to afford care.",
        goal_amount=750000,
        raised_amount=580000,
        priority=5,
        urgency=5,
        impact_score=5,
        tags=["cancer", "children", "treatment", "medical"],
        location="المستشفيات المتخصصة",
        beneficiaries=50
    ),
    CharityProject(
        id="health_002",
        name_ar="وحدات غسيل الكلى",
        name_en="Kidney Dialysis Units",
        category=Category.HEALTH.value,
        description_ar="توفير 10 أجهزة غسيل كلى وتغطية تكاليف العلاج لـ 100 مريض فشل كلوي.",
        description_en="Providing 10 dialysis machines and covering treatment costs for 100 kidney failure patients.",
        goal_amount=300000,
        raised_amount=150000,
        priority=5,
        urgency=5,
        impact_score=5,
        tags=["dialysis", "kidney", "equipment", "patients"],
        location="المستشفيات العامة",
        beneficiaries=100
    ),
    CharityProject(
        id="health_003",
        name_ar="عيادات متنقلة للقرى",
        name_en="Mobile Clinics for Villages",
        category=Category.HEALTH.value,
        description_ar="تشغيل 3 عيادات متنقلة لتوفير الرعاية الصحية للقرى النائية التي لا تتوفر فيها مستشفيات.",
        description_en="Operating 3 mobile clinics to provide healthcare to remote villages without hospitals.",
        goal_amount=400000,
        raised_amount=220000,
        priority=4,
        urgency=4,
        impact_score=5,
        tags=["mobile", "clinic", "rural", "healthcare"],
        location="القرى النائية",
        beneficiaries=30000
    ),
    CharityProject(
        id="health_004",
        name_ar="عمليات القلب للأطفال",
        name_en="Heart Surgery for Children",
        category=Category.HEALTH.value,
        description_ar="إجراء 25 عملية قلب مفتوح لأطفال يعانون من عيوب خلقية في القلب.",
        description_en="Performing 25 open-heart surgeries for children with congenital heart defects.",
        goal_amount=625000,
        raised_amount=400000,
        priority=5,
        urgency=5,
        impact_score=5,
        tags=["heart", "surgery", "children", "congenital"],
        location="مراكز القلب",
        beneficiaries=25
    ),
    CharityProject(
        id="health_005",
        name_ar="نظارات للأطفال المحتاجين",
        name_en="Eyeglasses for Children in Need",
        category=Category.HEALTH.value,
        description_ar="توفير نظارات طبية مجانية لـ 2000 طفل يعانون من مشاكل في النظر.",
        description_en="Providing free prescription glasses for 2000 children with vision problems.",
        goal_amount=100000,
        raised_amount=65000,
        priority=3,
        urgency=3,
        impact_score=4,
        tags=["eyeglasses", "vision", "children", "optical"],
        location="المدارس",
        beneficiaries=2000
    ),
    
    # ============= POVERTY (5 projects) =============
    CharityProject(
        id="pov_001",
        name_ar="سلال غذائية شهرية",
        name_en="Monthly Food Baskets",
        category=Category.POVERTY.value,
        description_ar="توزيع سلال غذائية شهرية على 500 أسرة محتاجة طوال العام.",
        description_en="Distributing monthly food baskets to 500 needy families throughout the year.",
        goal_amount=300000,
        raised_amount=180000,
        priority=4,
        urgency=5,
        impact_score=4,
        tags=["food", "families", "monthly", "nutrition"],
        location="الأحياء الفقيرة",
        beneficiaries=2500
    ),
    CharityProject(
        id="pov_002",
        name_ar="بناء مساكن للفقراء",
        name_en="Housing for the Poor",
        category=Category.POVERTY.value,
        description_ar="بناء 20 منزلاً للأسر الفقيرة التي تعيش في مساكن غير آمنة أو مؤقتة.",
        description_en="Building 20 homes for poor families living in unsafe or temporary housing.",
        goal_amount=800000,
        raised_amount=450000,
        priority=5,
        urgency=4,
        impact_score=5,
        tags=["housing", "building", "families", "shelter"],
        location="المناطق المحرومة",
        beneficiaries=100
    ),
    CharityProject(
        id="pov_003",
        name_ar="كفالة 1000 يتيم",
        name_en="Sponsoring 1000 Orphans",
        category=Category.POVERTY.value,
        description_ar="برنامج كفالة شاملة للأيتام يشمل التعليم والرعاية الصحية والدعم النفسي.",
        description_en="Comprehensive orphan sponsorship including education, healthcare, and psychological support.",
        goal_amount=1200000,
        raised_amount=890000,
        priority=5,
        urgency=4,
        impact_score=5,
        tags=["orphans", "sponsorship", "care", "children"],
        location="دور الأيتام",
        beneficiaries=1000
    ),
    CharityProject(
        id="pov_004",
        name_ar="كسوة الشتاء",
        name_en="Winter Clothing Drive",
        category=Category.POVERTY.value,
        description_ar="توفير ملابس شتوية دافئة لـ 3000 طفل وكبير من الأسر المحتاجة.",
        description_en="Providing warm winter clothing for 3000 children and adults from needy families.",
        goal_amount=150000,
        raised_amount=95000,
        priority=4,
        urgency=5,
        impact_score=3,
        tags=["clothing", "winter", "warm", "families"],
        location="المناطق الباردة",
        beneficiaries=3000
    ),
    CharityProject(
        id="pov_005",
        name_ar="مشاريع صغيرة للأرامل",
        name_en="Small Businesses for Widows",
        category=Category.POVERTY.value,
        description_ar="تمويل 50 مشروعاً صغيراً للأرامل لمساعدتهن على الاستقلال المادي.",
        description_en="Funding 50 small businesses for widows to help them achieve financial independence.",
        goal_amount=250000,
        raised_amount=120000,
        priority=4,
        urgency=3,
        impact_score=5,
        tags=["widows", "business", "empowerment", "income"],
        location="جميع المناطق",
        beneficiaries=50
    ),
    
    # ============= ANIMALS (5 projects) =============
    CharityProject(
        id="ani_001",
        name_ar="ملجأ للحيوانات الضالة",
        name_en="Shelter for Stray Animals",
        category=Category.ANIMALS.value,
        description_ar="بناء وتشغيل ملجأ يستوعب 200 حيوان ضال مع توفير الرعاية البيطرية والغذاء.",
        description_en="Building and operating a shelter for 200 stray animals with veterinary care and food.",
        goal_amount=180000,
        raised_amount=95000,
        priority=3,
        urgency=4,
        impact_score=4,
        tags=["shelter", "stray", "care", "rescue"],
        location="ضواحي المدينة",
        beneficiaries=200
    ),
    CharityProject(
        id="ani_002",
        name_ar="عيادة بيطرية مجانية",
        name_en="Free Veterinary Clinic",
        category=Category.ANIMALS.value,
        description_ar="تشغيل عيادة بيطرية مجانية لعلاج حيوانات الأسر المحتاجة وإنقاذ الحيوانات المصابة.",
        description_en="Operating a free veterinary clinic for pets of needy families and rescuing injured animals.",
        goal_amount=120000,
        raised_amount=70000,
        priority=3,
        urgency=4,
        impact_score=4,
        tags=["veterinary", "clinic", "free", "treatment"],
        location="وسط المدينة",
        beneficiaries=5000
    ),
    CharityProject(
        id="ani_003",
        name_ar="حماية الحياة البرية",
        name_en="Wildlife Protection",
        category=Category.ANIMALS.value,
        description_ar="حماية الحيوانات البرية المهددة بالانقراض ومكافحة الصيد الجائر.",
        description_en="Protecting endangered wildlife and combating illegal hunting.",
        goal_amount=350000,
        raised_amount=200000,
        priority=5,
        urgency=4,
        impact_score=5,
        tags=["wildlife", "protection", "endangered", "conservation"],
        location="المحميات الطبيعية",
        beneficiaries=0
    ),
    CharityProject(
        id="ani_004",
        name_ar="تعقيم الحيوانات الضالة",
        name_en="Stray Animal Sterilization",
        category=Category.ANIMALS.value,
        description_ar="برنامج تعقيم 500 حيوان ضال للحد من التكاثر العشوائي ومعاناة الحيوانات.",
        description_en="Sterilization program for 500 stray animals to control population and reduce suffering.",
        goal_amount=75000,
        raised_amount=40000,
        priority=4,
        urgency=4,
        impact_score=4,
        tags=["sterilization", "stray", "population", "welfare"],
        location="المدن الكبرى",
        beneficiaries=500
    ),
    CharityProject(
        id="ani_005",
        name_ar="إنقاذ الطيور المهاجرة",
        name_en="Migratory Bird Rescue",
        category=Category.ANIMALS.value,
        description_ar="إنشاء محطات إنقاذ للطيور المهاجرة المصابة وإعادة تأهيلها قبل إطلاقها.",
        description_en="Establishing rescue stations for injured migratory birds and rehabilitating them for release.",
        goal_amount=100000,
        raised_amount=55000,
        priority=3,
        urgency=3,
        impact_score=4,
        tags=["birds", "migratory", "rescue", "rehabilitation"],
        location="مسارات الهجرة",
        beneficiaries=0
    ),
]


# ===========================================
# User Preferences Model
# ===========================================

@dataclass
class UserPreferences:
    """Stores user preferences for recommendation scoring."""
    preferred_categories: List[str] = field(default_factory=list)
    keywords_mentioned: List[str] = field(default_factory=list)
    budget_preference: Optional[str] = None  # "small", "medium", "large"
    location_preference: Optional[str] = None
    impact_priority: bool = False  # Prefers high-impact projects
    urgency_priority: bool = False  # Prefers urgent projects
    near_goal_preference: bool = False  # Prefers projects close to goal


# ===========================================
# Charity Recommender Class
# ===========================================

class CharityRecommender:
    """
    Charity recommendation engine with intelligent matching and scoring.
    """
    
    def __init__(self, data_path: str = None):
        """Initialize recommender with optional custom data path."""
        self.data_path = data_path or os.getenv("BOOTH_CHARITIES_PATH", "booth_charities.json")
        self._projects: List[CharityProject] = []
        self._load_or_init()
    
    def _load_or_init(self) -> None:
        """Load projects from file or initialize with defaults."""
        if os.path.exists(self.data_path):
            try:
                with open(self.data_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._projects = [CharityProject.from_dict(p) for p in data]
                print(f"[CharityRecommender] Loaded {len(self._projects)} projects from {self.data_path}")
                return
            except Exception as e:
                print(f"[CharityRecommender] Error loading: {e}")
        
        # Initialize with defaults
        self._projects = list(DEFAULT_PROJECTS)
        self._save()
        print(f"[CharityRecommender] Initialized with {len(self._projects)} default projects")
    
    def _save(self) -> None:
        """Save projects to file."""
        try:
            with open(self.data_path, "w", encoding="utf-8") as f:
                json.dump([p.to_dict() for p in self._projects], f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[CharityRecommender] Error saving: {e}")
    
    # ===========================================
    # Query Methods
    # ===========================================
    
    def get_all_projects(self, active_only: bool = True) -> List[CharityProject]:
        """Get all projects."""
        if active_only:
            return [p for p in self._projects if p.is_active]
        return list(self._projects)
    
    def get_project(self, project_id: str) -> Optional[CharityProject]:
        """Get project by ID."""
        for p in self._projects:
            if p.id == project_id:
                return p
        return None
    
    def get_by_category(self, category: str, active_only: bool = True) -> List[CharityProject]:
        """Get projects by category."""
        projects = self.get_all_projects(active_only)
        return [p for p in projects if p.category == category]
    
    def get_categories(self) -> Dict[str, Dict]:
        """Get all category info."""
        return CATEGORY_INFO
    
    def get_category_names(self, lang: str = "ar") -> List[str]:
        """Get category names in specified language."""
        key = f"name_{lang}"
        return [info.get(key, info["name_en"]) for info in CATEGORY_INFO.values()]
    
    # ===========================================
    # Interest Matching
    # ===========================================
    
    def find_category_from_text(self, text: str) -> Optional[str]:
        """
        Identify category from user text using keyword matching.
        Returns category ID or None.
        """
        if not text:
            return None
        
        text_lower = text.lower()
        scores: Dict[str, int] = defaultdict(int)
        
        for cat_id, cat_info in CATEGORY_INFO.items():
            # Check Arabic keywords
            for kw in cat_info.get("keywords_ar", []):
                if kw in text:
                    scores[cat_id] += 2
            
            # Check English keywords
            for kw in cat_info.get("keywords_en", []):
                if kw in text_lower:
                    scores[cat_id] += 2
            
            # Check category name
            if cat_info["name_ar"] in text:
                scores[cat_id] += 5
            if cat_info["name_en"].lower() in text_lower:
                scores[cat_id] += 5
        
        if not scores:
            return None
        
        # Return highest scoring category
        best_cat = max(scores.keys(), key=lambda k: scores[k])
        return best_cat if scores[best_cat] > 0 else None
    
    def extract_keywords_from_text(self, text: str) -> List[str]:
        """Extract relevant keywords from user text."""
        if not text:
            return []
        
        found_keywords = []
        text_lower = text.lower()
        
        for cat_info in CATEGORY_INFO.values():
            for kw in cat_info.get("keywords_ar", []):
                if kw in text:
                    found_keywords.append(kw)
            for kw in cat_info.get("keywords_en", []):
                if kw in text_lower:
                    found_keywords.append(kw)
        
        return list(set(found_keywords))
    
    # ===========================================
    # Scoring System
    # ===========================================
    
    def calculate_project_score(
        self,
        project: CharityProject,
        preferences: UserPreferences
    ) -> float:
        """
        Calculate a score for a project based on user preferences.
        Score range: 0-100
        """
        score = 0.0
        
        # Base score from project's composite score (0-25 points)
        score += project.composite_score * 5
        
        # Category match (0-30 points)
        if project.category in preferences.preferred_categories:
            score += 30
        
        # Keyword match (0-20 points, 2 points per keyword)
        keyword_matches = 0
        for tag in project.tags:
            if tag.lower() in [k.lower() for k in preferences.keywords_mentioned]:
                keyword_matches += 1
        for kw in preferences.keywords_mentioned:
            if kw in project.name_ar or kw in project.description_ar:
                keyword_matches += 1
            if kw.lower() in project.name_en.lower() or kw.lower() in project.description_en.lower():
                keyword_matches += 1
        score += min(20, keyword_matches * 2)
        
        # Urgency preference (0-10 points)
        if preferences.urgency_priority and project.urgency >= 4:
            score += 10
        
        # Impact preference (0-10 points)
        if preferences.impact_priority and project.impact_score >= 4:
            score += 10
        
        # Near goal preference (0-10 points)
        if preferences.near_goal_preference and project.is_near_goal:
            score += 10
        
        # Budget preference (0-5 points)
        if preferences.budget_preference:
            if preferences.budget_preference == "small" and project.goal_amount < 200000:
                score += 5
            elif preferences.budget_preference == "medium" and 200000 <= project.goal_amount < 500000:
                score += 5
            elif preferences.budget_preference == "large" and project.goal_amount >= 500000:
                score += 5
        
        return min(100, score)
    
    def score_all_projects(
        self,
        preferences: UserPreferences,
        active_only: bool = True
    ) -> List[Tuple[CharityProject, float]]:
        """
        Score all projects based on preferences.
        Returns list of (project, score) tuples sorted by score descending.
        """
        projects = self.get_all_projects(active_only)
        scored = [(p, self.calculate_project_score(p, preferences)) for p in projects]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
    
    # ===========================================
    # Recommendation Methods
    # ===========================================
    
    def recommend_by_interest(
        self,
        interest_text: str,
        limit: int = 3
    ) -> List[CharityProject]:
        """
        Recommend projects based on interest text.
        Uses keyword matching and scoring.
        """
        # Build preferences from interest text
        category = self.find_category_from_text(interest_text)
        keywords = self.extract_keywords_from_text(interest_text)
        
        preferences = UserPreferences(
            preferred_categories=[category] if category else [],
            keywords_mentioned=keywords
        )
        
        # Score and get top projects
        scored = self.score_all_projects(preferences)
        
        # Get top scoring
        results = [p for p, score in scored[:limit] if score > 0]
        
        # Fallback to top recommendations if no matches
        if not results:
            results = self.get_top_recommendations(limit)
        
        return results
    
    def recommend_by_category(
        self,
        category: str,
        limit: int = 3
    ) -> List[CharityProject]:
        """Get top recommendations for a specific category."""
        projects = self.get_by_category(category)
        
        # Sort by composite score
        projects.sort(key=lambda p: p.composite_score, reverse=True)
        
        return projects[:limit]
    
    def recommend_by_preferences(
        self,
        preferences: UserPreferences,
        limit: int = 3
    ) -> List[CharityProject]:
        """Get recommendations based on detailed preferences."""
        scored = self.score_all_projects(preferences)
        return [p for p, _ in scored[:limit]]
    
    def get_top_recommendations(self, limit: int = 3) -> List[CharityProject]:
        """
        Get top recommendations based on priority, urgency, and impact.
        """
        projects = self.get_all_projects(active_only=True)
        
        # Sort by composite score
        projects.sort(key=lambda p: p.composite_score, reverse=True)
        
        return projects[:limit]
    
    def get_urgent_projects(self, limit: int = 3) -> List[CharityProject]:
        """Get most urgent projects."""
        projects = self.get_all_projects(active_only=True)
        projects.sort(key=lambda p: p.urgency, reverse=True)
        return projects[:limit]
    
    def get_near_goal_projects(self, limit: int = 3) -> List[CharityProject]:
        """Get projects close to reaching their goal."""
        projects = [p for p in self.get_all_projects() if p.is_near_goal]
        projects.sort(key=lambda p: p.progress_percent, reverse=True)
        return projects[:limit]
    
    # ===========================================
    # Management Methods
    # ===========================================
    
    def add_project(self, project: CharityProject) -> None:
        """Add a new project."""
        project.created_at = datetime.now().isoformat()
        project.updated_at = project.created_at
        self._projects.append(project)
        self._save()
    
    def update_project(self, project_id: str, **updates) -> bool:
        """Update project fields."""
        project = self.get_project(project_id)
        if not project:
            return False
        
        for key, value in updates.items():
            if hasattr(project, key):
                setattr(project, key, value)
        
        project.updated_at = datetime.now().isoformat()
        self._save()
        return True

    def delete_project(self, project_id: str) -> bool:
        """Delete a project by ID."""
        for idx, project in enumerate(self._projects):
            if project.id == project_id:
                self._projects.pop(idx)
                self._save()
                return True
        return False
    
    def record_donation(self, project_id: str, amount: float) -> bool:
        """Record a donation to a project."""
        project = self.get_project(project_id)
        if project:
            project.raised_amount += amount
            project.updated_at = datetime.now().isoformat()
            self._save()
            return True
        return False
    
    def get_statistics(self) -> Dict:
        """Get overall statistics."""
        projects = self.get_all_projects(active_only=False)
        active = [p for p in projects if p.is_active]
        
        return {
            "total_projects": len(projects),
            "active_projects": len(active),
            "total_goal": sum(p.goal_amount for p in active),
            "total_raised": sum(p.raised_amount for p in active),
            "total_beneficiaries": sum(p.beneficiaries for p in active),
            "projects_by_category": {
                cat: len([p for p in active if p.category == cat])
                for cat in Category
            },
            "near_goal_count": len([p for p in active if p.is_near_goal])
        }


# ===========================================
# Arabic Message Formatters
# ===========================================

class CharityMessages:
    """Arabic message templates for charity interactions."""
    
    @staticmethod
    def intro() -> str:
        return "عندنا مشاريع خيرية متنوعة وحابين نعرفك عليها."
    
    @staticmethod
    def category_list() -> str:
        categories = [f"{info['icon']} {info['name_ar']}" for info in CATEGORY_INFO.values()]
        return "المجالات المتوفرة:\n" + "\n".join(categories) + "\n\nوش المجال اللي يهمك؟"
    
    @staticmethod
    def project_brief(project: CharityProject) -> str:
        progress = f"{int(project.progress_percent)}%"
        return f"{project.name_ar} - وصلنا لـ{progress} من الهدف."
    
    @staticmethod
    def project_details(project: CharityProject) -> str:
        goal = f"{int(project.goal_amount):,}"
        raised = f"{int(project.raised_amount):,}"
        remaining = f"{int(project.remaining_amount):,}"
        progress = f"{int(project.progress_percent)}%"
        
        return f"""📌 {project.name_ar}

{project.description_ar}

💰 الهدف: {goal} ريال
✅ تم جمع: {raised} ريال ({progress})
⏳ المتبقي: {remaining} ريال
👥 المستفيدون: {project.beneficiaries:,} شخص"""
    
    @staticmethod
    def multiple_recommendations(projects: List[CharityProject]) -> str:
        if not projects:
            return "عذراً، ما لقيت مشاريع مناسبة حالياً."
        
        if len(projects) == 1:
            return f"لقيت لك مشروع مناسب: {projects[0].name_ar}"
        
        intro = f"لقيت لك {len(projects)} مشاريع تناسب اهتمامك:\n\n"
        items = []
        for i, p in enumerate(projects, 1):
            progress = f"{int(p.progress_percent)}%"
            items.append(f"{i}. {p.name_ar} ({progress})")
        
        return intro + "\n".join(items) + "\n\nأي واحد تبي تعرف عنه أكثر؟"
    
    @staticmethod
    def category_intro(category: str) -> str:
        info = CATEGORY_INFO.get(category, {})
        icon = info.get("icon", "📋")
        name = info.get("name_ar", category)
        desc = info.get("description_ar", "")
        return f"{icon} مشاريع {name}\n{desc}"
    
    @staticmethod
    def thank_you(name: str = "") -> str:
        if name:
            return f"شكراً {name}! جزاك الله خير على اهتمامك بالعمل الخيري."
        return "شكراً لك! جزاك الله خير على اهتمامك بالعمل الخيري."
    
    @staticmethod
    def no_preference() -> str:
        return "طيب، خليني أعرض عليك أبرز المشاريع المحتاجة دعمكم."


# ===========================================
# Global Instance
# ===========================================

CHARITY_RECOMMENDER = CharityRecommender()


# ===========================================
# CLI Demo
# ===========================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Charity Recommender Demo")
    print("=" * 60)
    
    recommender = CHARITY_RECOMMENDER
    
    # Show statistics
    stats = recommender.get_statistics()
    print(f"\n📊 Statistics:")
    print(f"   Total Projects: {stats['total_projects']}")
    print(f"   Active Projects: {stats['active_projects']}")
    print(f"   Total Goal: ${stats['total_goal']:,.0f}")
    print(f"   Total Raised: ${stats['total_raised']:,.0f}")
    print(f"   Near Goal: {stats['near_goal_count']}")
    
    # Show categories
    print(f"\n📁 Categories:")
    for cat, info in CATEGORY_INFO.items():
        count = len(recommender.get_by_category(cat))
        print(f"   {info['icon']} {info['name_en']}: {count} projects")
    
    # Demo interest matching
    print("\n" + "-" * 60)
    test_interests = [
        "أبي أساعد الأطفال في التعليم",
        "I want to help the environment",
        "الصحة والمرضى",
        "حيوانات ضالة",
        "فقراء ومحتاجين"
    ]
    
    for interest in test_interests:
        print(f"\n🔍 Interest: '{interest}'")
        recommendations = recommender.recommend_by_interest(interest, limit=3)
        print("   Top 3 Recommendations:")
        for i, p in enumerate(recommendations, 1):
            print(f"   {i}. {p.name_en} ({p.category})")
    
    print("\n" + "=" * 60)
