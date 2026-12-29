"""Support-ticket triage: category, priority, escalation.

Honest labelling: this is transparent rule-based keyword scoring, not a
trained ML model. Every decision returns the matched signals so a human
can see *why*. The interface is the seam where a fine-tuned classifier
could replace the rules later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CATEGORY_KEYWORDS: dict[str, dict[str, int]] = {
    "billing": {
        "invoice": 3, "billing": 3, "refund": 3, "charged": 3, "payment": 2,
        "price": 1, "subscription": 2, "renewal": 2, "vat": 2, "receipt": 2,
        "discount": 1, "plan upgrade": 2, "downgrade": 2,
    },
    "account_access": {
        "password": 3, "login": 3, "log in": 3, "locked out": 3, "sso": 3,
        "saml": 3, "mfa": 3, "two-factor": 3, "sign in": 3, "access denied": 2,
        "permission": 1, "invite": 1, "deactivate": 2,
    },
    "technical_bug": {
        "error": 2, "bug": 3, "crash": 3, "broken": 2, "not working": 3,
        "500": 2, "timeout": 2, "fails": 2, "failed": 2, "exception": 2,
        "slow": 1, "blank page": 3, "data loss": 3, "sync": 1,
    },
    "security": {
        "security": 3, "breach": 4, "unauthorized": 3, "vulnerability": 3,
        "phishing": 3, "suspicious": 2, "compliance": 2, "gdpr": 2, "soc 2": 2,
        "penetration": 2, "leaked": 3,
    },
    "feature_request": {
        "feature request": 4, "would be nice": 2, "please add": 3,
        "enhancement": 3, "roadmap": 2, "integration with": 1, "wish": 1,
        "support for": 1,
    },
    "data_and_api": {
        "api": 2, "export": 2, "import": 2, "webhook": 3, "rate limit": 3,
        "csv": 2, "migration": 2, "backup": 2, "restore": 2, "endpoint": 2,
    },
}

# (phrase, weight) signals per priority level, checked high to low.
PRIORITY_SIGNALS: dict[str, dict[str, int]] = {
    "critical": {
        "outage": 4, "service down": 4, "completely down": 4, "data loss": 4,
        "security breach": 4, "all users": 3, "cannot login": 3,
        "can't login": 3, "production down": 4, "urgent": 2, "asap": 2,
        "blocking": 2, "blocked": 1,
    },
    "high": {
        "deadline": 2, "today": 1, "escalate": 2, "escalation": 2,
        "repeatedly": 1, "still not": 1, "angry": 2, "frustrated": 1,
        "sla": 2, "important": 1,
    },
    "low": {
        "when you get a chance": 2, "no rush": 3, "minor": 2, "cosmetic": 2,
        "typo": 2, "suggestion": 1, "curious": 1,
    },
}

ESCALATION_SIGNALS: dict[str, int] = {
    "legal": 3, "lawyer": 3, "cancel our contract": 3, "churn": 3,
    "switching to": 2, "executive": 2, "ceo": 2, "unacceptable": 3,
    "third time": 3, "again and again": 2, "sla breach": 3,
    "breach of contract": 3, "refund immediately": 2, "furious": 2,
    "escalate": 2, "manager": 1, "complaint": 1,
}


@dataclass
class TriageResult:
    category: str
    category_scores: dict[str, int]
    priority: str
    escalate: bool
    reasons: list[str] = field(default_factory=list)


def _score(text: str, keywords: dict[str, int]) -> tuple[int, list[str]]:
    score = 0
    matched: list[str] = []
    for phrase, weight in keywords.items():
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            score += weight
            matched.append(phrase)
    return score, matched


def classify_ticket(subject: str, body: str) -> TriageResult:
    text = f"{subject}\n{body}".lower()
    reasons: list[str] = []

    category_scores: dict[str, int] = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        score, matched = _score(text, keywords)
        category_scores[category] = score
        if matched:
            reasons.append(f"{category}: matched {', '.join(matched)}")
    best_category = max(category_scores, key=lambda c: category_scores[c])
    if category_scores[best_category] == 0:
        best_category = "general"

    critical, critical_hits = _score(text, PRIORITY_SIGNALS["critical"])
    high, high_hits = _score(text, PRIORITY_SIGNALS["high"])
    low, low_hits = _score(text, PRIORITY_SIGNALS["low"])
    if critical >= 4:
        priority = "critical"
        reasons.append(f"critical priority: {', '.join(critical_hits)}")
    elif critical >= 2 or high >= 2:
        priority = "high"
        reasons.append(
            f"high priority: {', '.join(critical_hits + high_hits)}"
        )
    elif low >= 2 and high == 0 and critical == 0:
        priority = "low"
        reasons.append(f"low priority: {', '.join(low_hits)}")
    else:
        priority = "normal"

    escalation_score, escalation_hits = _score(text, ESCALATION_SIGNALS)
    escalate = escalation_score >= 3 or priority == "critical"
    if escalation_hits:
        reasons.append(f"escalation signals: {', '.join(escalation_hits)}")
    if priority == "critical" and escalation_score < 3:
        reasons.append("escalated because priority is critical")

    return TriageResult(
        category=best_category,
        category_scores=category_scores,
        priority=priority,
        escalate=escalate,
        reasons=reasons,
    )
