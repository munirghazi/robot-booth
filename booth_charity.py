"""
Charity projects database and recommendation engine.
Stores charity projects with categories, descriptions, and donation info.
Provides intelligent recommendations based on visitor interests.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field, asdict
from typing import Optional

from booth_config import _env_bool

# Configuration
CHARITY_DATA_PATH = os.getenv("BOOTH_CHARITY_DATA_PATH", "booth_charities.json")
CHARITY_SHUFFLE_RECOMMENDATIONS = _env_bool("BOOTH_CHARITY_SHUFFLE", True)
CHARITY_MAX_RECOMMENDATIONS = int(os.getenv("BOOTH_CHARITY_MAX_RECS", "3"))


@dataclass
class CharityProject:
    """Represents a single charity project."""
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
    priority: int = 1  # Higher = more priority in recommendations
    tags: list[str] = field(default_factory=list)

    @property
    def progress_percent(self) -> float:
        if self.goal_amount <= 0:
            return 0.0
        return min(100.0, (self.raised_amount / self.goal_amount) * 100)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CharityProject":
        return cls(**data)


# --- Charity Categories ---
CATEGORY_EDUCATION = "education"
CATEGORY_HEALTH = "health"
CATEGORY_ORPHANS = "orphans"
CATEGORY_POVERTY = "poverty"
CATEGORY_WATER = "water"
CATEGORY_MOSQUE = "mosque"
CATEGORY_EMERGENCY = "emergency"
CATEGORY_ENVIRONMENT = "environment"

CATEGORIES = {
    CATEGORY_EDUCATION: {
        "ar": "التعليم",
        "en": "Education",
        "keywords_ar": ["تعليم", "مدرسة", "طلاب", "كتب", "دراسة", "جامعة", "منحة"],
        "keywords_en": ["education", "school", "students", "books", "study", "university", "scholarship"],
    },
    CATEGORY_HEALTH: {
        "ar": "الصحة",
        "en": "Health",
        "keywords_ar": ["صحة", "مستشفى", "علاج", "طبي", "دواء", "مرضى", "عملية"],
        "keywords_en": ["health", "hospital", "treatment", "medical", "medicine", "patients", "surgery"],
    },
    CATEGORY_ORPHANS: {
        "ar": "كفالة الأيتام",
        "en": "Orphan Care",
        "keywords_ar": ["يتيم", "أيتام", "كفالة", "رعاية", "أطفال"],
        "keywords_en": ["orphan", "orphans", "sponsorship", "care", "children"],
    },
    CATEGORY_POVERTY: {
        "ar": "مكافحة الفقر",
        "en": "Poverty Relief",
        "keywords_ar": ["فقر", "فقراء", "محتاج", "مساعدة", "إعانة", "سكن", "طعام"],
        "keywords_en": ["poverty", "poor", "needy", "help", "aid", "housing", "food"],
    },
    CATEGORY_WATER: {
        "ar": "المياه",
        "en": "Water",
        "keywords_ar": ["ماء", "مياه", "بئر", "آبار", "سقيا"],
        "keywords_en": ["water", "well", "wells", "drinking"],
    },
    CATEGORY_MOSQUE: {
        "ar": "المساجد",
        "en": "Mosques",
        "keywords_ar": ["مسجد", "جامع", "صلاة", "بناء مسجد"],
        "keywords_en": ["mosque", "prayer", "build mosque", "masjid"],
    },
    CATEGORY_EMERGENCY: {
        "ar": "الطوارئ والإغاثة",
        "en": "Emergency Relief",
        "keywords_ar": ["طوارئ", "إغاثة", "كارثة", "زلزال", "فيضان", "حرب", "لاجئين"],
        "keywords_en": ["emergency", "relief", "disaster", "earthquake", "flood", "war", "refugees"],
    },
    CATEGORY_ENVIRONMENT: {
        "ar": "البيئة",
        "en": "Environment",
        "keywords_ar": ["بيئة", "شجرة", "تشجير", "نظافة", "إعادة تدوير"],
        "keywords_en": ["environment", "tree", "planting", "clean", "recycling"],
    },
}


# --- Default Charity Projects ---
DEFAULT_CHARITIES: list[CharityProject] = [
    CharityProject(
        id="edu_001",
        name_ar="منح دراسية للطلاب المحتاجين",
        name_en="Scholarships for Needy Students",
        category=CATEGORY_EDUCATION,
        description_ar="نقدم منح دراسية كاملة للطلاب المتفوقين من الأسر المحتاجة لإكمال تعليمهم الجامعي.",
        description_en="Full scholarships for outstanding students from needy families to complete university education.",
        goal_amount=500000,
        raised_amount=320000,
        priority=2,
        tags=["students", "university", "scholarship"],
    ),
    CharityProject(
        id="edu_002",
        name_ar="بناء مدارس في القرى النائية",
        name_en="Building Schools in Remote Villages",
        category=CATEGORY_EDUCATION,
        description_ar="نبني مدارس حديثة في القرى النائية لتوفير التعليم للأطفال الذين لا تتوفر لديهم مدارس قريبة.",
        description_en="Building modern schools in remote villages to provide education for children without nearby schools.",
        goal_amount=1000000,
        raised_amount=450000,
        priority=3,
        tags=["school", "building", "rural"],
    ),
    CharityProject(
        id="health_001",
        name_ar="علاج الأطفال المرضى",
        name_en="Treatment for Sick Children",
        category=CATEGORY_HEALTH,
        description_ar="نوفر العلاج والرعاية الطبية للأطفال المصابين بأمراض مزمنة من الأسر غير القادرة.",
        description_en="Medical treatment and care for children with chronic illnesses from families unable to afford care.",
        goal_amount=750000,
        raised_amount=580000,
        priority=3,
        tags=["children", "medical", "treatment"],
    ),
    CharityProject(
        id="health_002",
        name_ar="وحدات غسيل كلى",
        name_en="Kidney Dialysis Units",
        category=CATEGORY_HEALTH,
        description_ar="نوفر أجهزة غسيل الكلى ونتكفل بتكاليف العلاج لمرضى الفشل الكلوي المحتاجين.",
        description_en="Providing dialysis machines and covering treatment costs for needy kidney failure patients.",
        goal_amount=300000,
        raised_amount=150000,
        priority=2,
        tags=["dialysis", "kidney", "equipment"],
    ),
    CharityProject(
        id="orphan_001",
        name_ar="كفالة 1000 يتيم",
        name_en="Sponsoring 1000 Orphans",
        category=CATEGORY_ORPHANS,
        description_ar="برنامج كفالة شاملة للأيتام يشمل التعليم والرعاية الصحية والدعم النفسي.",
        description_en="Comprehensive orphan sponsorship program including education, healthcare, and psychological support.",
        goal_amount=1200000,
        raised_amount=890000,
        priority=3,
        tags=["orphan", "care", "comprehensive"],
    ),
    CharityProject(
        id="poverty_001",
        name_ar="سلال غذائية للأسر المحتاجة",
        name_en="Food Baskets for Needy Families",
        category=CATEGORY_POVERTY,
        description_ar="نوزع سلال غذائية شهرية على الأسر المحتاجة في المناطق الفقيرة.",
        description_en="Monthly food basket distribution to needy families in poor areas.",
        goal_amount=200000,
        raised_amount=120000,
        priority=2,
        tags=["food", "families", "monthly"],
    ),
    CharityProject(
        id="poverty_002",
        name_ar="بناء مساكن للفقراء",
        name_en="Housing for the Poor",
        category=CATEGORY_POVERTY,
        description_ar="نبني مساكن آمنة وكريمة للأسر الفقيرة التي تعيش في ظروف سكنية صعبة.",
        description_en="Building safe and dignified homes for poor families living in difficult housing conditions.",
        goal_amount=800000,
        raised_amount=250000,
        priority=2,
        tags=["housing", "building", "families"],
    ),
    CharityProject(
        id="water_001",
        name_ar="حفر آبار مياه في أفريقيا",
        name_en="Drilling Water Wells in Africa",
        category=CATEGORY_WATER,
        description_ar="نحفر آبار مياه نظيفة في القرى الأفريقية التي تعاني من شح المياه.",
        description_en="Drilling clean water wells in African villages suffering from water scarcity.",
        goal_amount=400000,
        raised_amount=280000,
        priority=3,
        tags=["wells", "africa", "clean water"],
    ),
    CharityProject(
        id="mosque_001",
        name_ar="بناء مساجد في المناطق النائية",
        name_en="Building Mosques in Remote Areas",
        category=CATEGORY_MOSQUE,
        description_ar="نبني مساجد في المناطق النائية التي لا يوجد فيها أماكن للصلاة.",
        description_en="Building mosques in remote areas where there are no places for prayer.",
        goal_amount=600000,
        raised_amount=400000,
        priority=2,
        tags=["mosque", "building", "prayer"],
    ),
    CharityProject(
        id="emergency_001",
        name_ar="إغاثة المتضررين من الكوارث",
        name_en="Disaster Relief",
        category=CATEGORY_EMERGENCY,
        description_ar="نقدم مساعدات عاجلة للمتضررين من الكوارث الطبيعية والأزمات الإنسانية.",
        description_en="Providing urgent assistance to victims of natural disasters and humanitarian crises.",
        goal_amount=500000,
        raised_amount=350000,
        priority=3,
        tags=["emergency", "disaster", "urgent"],
    ),
    CharityProject(
        id="env_001",
        name_ar="مبادرة تشجير المدن",
        name_en="Urban Tree Planting Initiative",
        category=CATEGORY_ENVIRONMENT,
        description_ar="نزرع آلاف الأشجار في المدن لتحسين جودة الهواء وتجميل البيئة.",
        description_en="Planting thousands of trees in cities to improve air quality and beautify the environment.",
        goal_amount=150000,
        raised_amount=80000,
        priority=1,
        tags=["trees", "urban", "green"],
    ),
]


class CharityDatabase:
    """Manages charity projects and provides recommendations."""

    def __init__(self, data_path: str = CHARITY_DATA_PATH):
        self.data_path = data_path
        self._projects: list[CharityProject] = []
        self._load_or_init()

    def _load_or_init(self) -> None:
        """Load from file or initialize with defaults."""
        if os.path.exists(self.data_path):
            try:
                with open(self.data_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._projects = [CharityProject.from_dict(p) for p in data]
                return
            except Exception:
                pass
        # Initialize with defaults
        self._projects = list(DEFAULT_CHARITIES)
        self._save()

    def _save(self) -> None:
        """Save projects to file."""
        try:
            with open(self.data_path, "w", encoding="utf-8") as f:
                json.dump([p.to_dict() for p in self._projects], f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def get_all_projects(self, active_only: bool = True) -> list[CharityProject]:
        """Get all charity projects."""
        if active_only:
            return [p for p in self._projects if p.is_active]
        return list(self._projects)

    def get_project_by_id(self, project_id: str) -> Optional[CharityProject]:
        """Get a specific project by ID."""
        for p in self._projects:
            if p.id == project_id:
                return p
        return None

    def get_projects_by_category(self, category: str, active_only: bool = True) -> list[CharityProject]:
        """Get all projects in a category."""
        projects = self.get_all_projects(active_only)
        return [p for p in projects if p.category == category]

    def get_categories(self) -> dict:
        """Get all available categories with their info."""
        return CATEGORIES

    def get_category_names_ar(self) -> list[str]:
        """Get Arabic names of all categories."""
        return [info["ar"] for info in CATEGORIES.values()]

    def recommend_by_interest(self, interest_text: str, limit: int = CHARITY_MAX_RECOMMENDATIONS) -> list[CharityProject]:
        """
        Recommend projects based on user's expressed interest.
        Uses keyword matching against categories and tags.
        """
        interest_lower = interest_text.lower()
        scores: dict[str, float] = {}

        for project in self.get_all_projects(active_only=True):
            score = 0.0

            # Check category keywords
            cat_info = CATEGORIES.get(project.category, {})
            for kw in cat_info.get("keywords_ar", []):
                if kw in interest_text:
                    score += 2.0
            for kw in cat_info.get("keywords_en", []):
                if kw in interest_lower:
                    score += 2.0

            # Check project tags
            for tag in project.tags:
                if tag.lower() in interest_lower:
                    score += 1.5

            # Check project name
            if any(word in project.name_ar for word in interest_text.split()):
                score += 1.0
            if any(word.lower() in project.name_en.lower() for word in interest_text.split()):
                score += 1.0

            # Boost by priority
            score *= (1 + project.priority * 0.1)

            # Boost projects close to goal (urgency)
            if 70 <= project.progress_percent < 100:
                score *= 1.2

            scores[project.id] = score

        # Get top scoring projects
        sorted_ids = sorted(scores.keys(), key=lambda pid: scores[pid], reverse=True)
        results = []
        for pid in sorted_ids:
            if scores[pid] > 0:
                project = self.get_project_by_id(pid)
                if project:
                    results.append(project)
            if len(results) >= limit:
                break

        # If no matches, return top priority projects
        if not results:
            results = self.get_top_recommendations(limit)

        if CHARITY_SHUFFLE_RECOMMENDATIONS and len(results) > 1:
            random.shuffle(results)

        return results[:limit]

    def recommend_by_category(self, category: str, limit: int = CHARITY_MAX_RECOMMENDATIONS) -> list[CharityProject]:
        """Get recommendations for a specific category."""
        projects = self.get_projects_by_category(category)
        # Sort by priority and progress
        projects.sort(key=lambda p: (p.priority, p.progress_percent), reverse=True)
        return projects[:limit]

    def get_top_recommendations(self, limit: int = CHARITY_MAX_RECOMMENDATIONS) -> list[CharityProject]:
        """Get top priority recommendations across all categories."""
        projects = self.get_all_projects(active_only=True)
        # Sort by priority, then by progress (close to goal = more urgent)
        projects.sort(key=lambda p: (p.priority, p.progress_percent), reverse=True)
        return projects[:limit]

    def find_category_from_text(self, text: str) -> Optional[str]:
        """Try to identify a category from user text."""
        text_lower = text.lower()

        for cat_id, cat_info in CATEGORIES.items():
            # Check Arabic keywords
            for kw in cat_info.get("keywords_ar", []):
                if kw in text:
                    return cat_id
            # Check English keywords
            for kw in cat_info.get("keywords_en", []):
                if kw in text_lower:
                    return cat_id
            # Check category name
            if cat_info["ar"] in text or cat_info["en"].lower() in text_lower:
                return cat_id

        return None

    def add_project(self, project: CharityProject) -> None:
        """Add a new project."""
        self._projects.append(project)
        self._save()

    def update_donation(self, project_id: str, amount: float) -> bool:
        """Update raised amount for a project."""
        project = self.get_project_by_id(project_id)
        if project:
            project.raised_amount += amount
            self._save()
            return True
        return False


# Global instance
CHARITY_DB = CharityDatabase()


# --- Arabic Message Templates ---
def format_charity_intro_ar() -> str:
    """Introduction to charity section."""
    return "عندنا مشاريع خيرية كثيرة وحابين نعرفك عليها."


def format_category_list_ar() -> str:
    """List of available categories."""
    categories = [CATEGORIES[cat]["ar"] for cat in CATEGORIES]
    return "عندنا مجالات مثل: " + "، ".join(categories) + ". وش المجال اللي يهمك؟"


def format_project_recommendation_ar(project: CharityProject) -> str:
    """Format a single project recommendation."""
    progress = f"{int(project.progress_percent)}%"
    return (
        f"مشروع {project.name_ar}. "
        f"{project.description_ar} "
        f"وصلنا لـ{progress} من الهدف."
    )


def format_multiple_recommendations_ar(projects: list[CharityProject]) -> str:
    """Format multiple project recommendations."""
    if not projects:
        return "ما لقيت مشاريع مناسبة حاليًا."

    if len(projects) == 1:
        return format_project_recommendation_ar(projects[0])

    intro = f"لقيت لك {len(projects)} مشاريع تناسب اهتمامك. "
    details = []
    for i, p in enumerate(projects, 1):
        details.append(f"المشروع {i}: {p.name_ar}")

    return intro + ". ".join(details) + ". تبي أعطيك تفاصيل أكثر عن أي واحد؟"


def format_project_details_ar(project: CharityProject) -> str:
    """Format detailed project information."""
    goal = f"{int(project.goal_amount):,}"
    raised = f"{int(project.raised_amount):,}"
    remaining = f"{int(project.goal_amount - project.raised_amount):,}"

    return (
        f"مشروع {project.name_ar}. "
        f"{project.description_ar} "
        f"هدفنا جمع {goal} ريال، ووصلنا حاليًا لـ{raised} ريال. "
        f"باقي {remaining} ريال للهدف."
    )


def format_donation_thanks_ar(name: str = "") -> str:
    """Thank the visitor."""
    if name:
        return f"شكرًا لك يا {name}! جزاك الله خير على اهتمامك بالخير."
    return "شكرًا لك! جزاك الله خير على اهتمامك بالخير."


def format_no_preference_ar() -> str:
    """When visitor has no preference."""
    return "طيب، خليني أعطيك أبرز المشاريع اللي عندنا."
