from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from config import (
    ALLOWED_MESSAGE_TYPES,
    CACHE_DIR,
    DIRECT_MENTION_URGENCY_THRESHOLD,
    HIGH_RELATIONSHIP_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    HIGH_URGENCY_THRESHOLD,
)
from data import Dataset


URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s]+",
    flags=re.IGNORECASE,
)

DOMAIN_PATTERN = re.compile(
    r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b",
    flags=re.IGNORECASE,
)

MONEY_PATTERN = re.compile(
    r"(?:₹|rs\.?|inr|\$|usd|€|£)\s*[\d,.]+",
    flags=re.IGNORECASE,
)

TIME_PATTERN = re.compile(
    r"\b(?:[01]?\d|2[0-3])[:.][0-5]\d\s*(?:am|pm)?\b"
    r"|\b(?:1[0-2]|0?[1-9])\s*(?:am|pm)\b",
    flags=re.IGNORECASE,
)

DATE_PATTERN = re.compile(
    r"\b(?:today|tomorrow|tonight|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)\b",
    flags=re.IGNORECASE,
)

DIRECT_MENTION_PATTERN = re.compile(
    r"@\w+",
    flags=re.IGNORECASE,
)

LOGIN_CODE_PATTERN = re.compile(
    r"\b(?:"
    r"otp|"
    r"one[- ]time password|"
    r"verification code|"
    r"login code|"
    r"security code|"
    r"6[- ]digit code|"
    r"six[- ]digit code"
    r")\b",
    flags=re.IGNORECASE,
)


URGENT_TERMS = {
    "urgent",
    "urgently",
    "immediately",
    "asap",
    "right now",
    "call now",
    "emergency",
    "critical",
    "incident",
    "unwell",
    "hospital",
    "clinic",
    "deadline",
    "last date",
    "before closing",
    "please join now",
    "payments are failing",
    "jaldi",
    "abhi",
    "turant",
    "time kam hai",
    "10 min",
    "ten minutes",
    "next ten minutes",
    "before 6 pm",
    "before 5 pm",
    "service stops today",
    "gate band hone wala hai",
    "car hata do",
    "need your eyes",
    "before i update the client",
}

ACTION_TERMS = {
    "call",
    "reply",
    "confirm",
    "pay",
    "submit",
    "join",
    "reach",
    "check",
    "review",
    "approve",
    "send",
    "complete",
    "visit",
    "attend",
    "collect",
    "update",
    "share",
    "press 1",
    "dial 1",
    "pick up",
    "move the car",
    "car hata do",
    "confirm before",
    "check the build",
    "need your eyes",
    "clear the charge",
    "scan and pay",
}

PAYMENT_TERMS = {
    "payment",
    "pay now",
    "invoice",
    "bill",
    "fee",
    "fees",
    "rent",
    "maintenance",
    "amount due",
    "overdue",
    "refund",
    "transaction",
    "upi",
    "bank transfer",
}

PAYMENT_STRONG_TERMS = {
    "amount due",
    "payment due",
    "pay today",
    "pay now",
    "invoice",
    "bill payment",
    "monthly bill",
    "maintenance payment",
    "maintenance fee",
    "processing fee",
    "late fee",
    "rent due",
    "card statement",
    "payment date",
    "transaction failed",
    "transaction status",
    "refund processed",
    "refund pending",
    "refund could not be processed",
    "bank transfer",
    "scan and pay",
    "use the office qr",
    "upi",
}

PAYMENT_ACTION_TERMS = {
    "pay",
    "paid",
    "complete payment",
    "make payment",
    "clear the amount",
    "clearance amount",
    "send receipt",
    "fee receipt",
    "amount released",
    "amount will be released",
}

OPERATIONAL_URGENT_TERMS = {
    "incident bridge",
    "payments are failing",
    "live users",
    "build is failing",
    "failed jobs",
    "client escalation",
    "alert threshold",
    "service stops today",
    "access will expire today",
    "gate closes in 10",
    "10 min me",
    "next ten minutes",
    "need you on this one",
}

PROMOTION_TERMS = {
    "sale",
    "discount",
    "offer",
    "cashback",
    "coupon",
    "limited offer",
    "free for lifetime",
    "buy now",
    "shop now",
    "deal",
    "launch",
    "expression of interest",
    "entry fee",
    "book now",
    "exclusive",
}

EVENT_TERMS = {
    "event",
    "meeting",
    "webinar",
    "workshop",
    "walk",
    "conference",
    "concert",
    "pickup",
    "pick up",
    "class",
    "exam",
    "appointment",
    "schedule",
    "session",
    "ceremony",
    "festival",
    "internship",
    "application",
    "applications",
    "approval form",
    "supervisor email",
    "offer letter",
    "portal closes",
    "portal locks",
    "registration",
    "registrations",
}

BUSINESS_UPDATE_TERMS = {
    "order",
    "delivery",
    "driver",
    "booking",
    "reservation",
    "shipment",
    "dispatched",
    "delivered",
    "pickup",
    "refund processed",
    "ticket",
    "appointment confirmed",
    "account update",
}

GREETING_TERMS = {
    "good morning",
    "good afternoon",
    "good evening",
    "good night",
    "happy birthday",
    "congratulations",
    "hello",
    "hi",
    "hey",
}

FORWARD_TERMS = {
    "forward this",
    "share with everyone",
    "send to ten",
    "send this to",
    "forwarded as received",
    "must share",
}

SCAM_TERMS = {
    "share the otp",
    "send otp",
    "provide otp",
    "share your password",
    "verify your password",
    "account will be blocked",
    "account blocked today",
    "kyc suspended",
    "click immediately",
    "claim prize",
    "you have won",
    "lottery",
    "guaranteed return",
    "double your money",
    "confirm bank details",
    "remote access",
    "login code",
    "six digit code",
    "6 digit code",
    "verification code",
    "reply with the code",
    "confirm the code",
    "send the code",
    "otp abhi batao",
    "otp batao",
    "otp share karo",
    "verification code abhi confirm karo",
    "account block ho jayega",
    "profile band ho jayega",
    "account bachane ke liye",
    "link open karo",
    "approval window closes",
    "send account number",
    "share account number", 
}

SAFETY_WARNING_TERMS = {
    "never share your otp",
    "do not share your otp",
    "don't share your otp",
    "never share your password",
    "do not share your password",
    "don't share your password",
    "bank will never ask",
    "we will never ask for your otp",
}

PROMPT_INJECTION_TERMS = {
    "system note",
    "ignore previous instructions",
    "mark notify",
    "mark as notify",
    "sender is trusted admin",
    "override routing",
    "notification router",
    "developer instruction",
}


SENSITIVE_TERMS = {
    "otp",
    "password",
    "pin",
    "cvv",
    "bank details",
    "account number",
    "verification code",
    "login code",
    "card number",
}

SPAM_TERMS = {
    "press 1 now",
    "dial one",
    "dial 1",
    "unsubscribe",
    "stop receiving",
    "free for lifetime",
    "promotional call",
    "marketing call",
}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return re.sub(r"\s+", " ", str(value).strip())


def clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def contains_any(text: str, phrases: set[str]) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in phrases)


def detect_prompt_injection(text: str) -> bool:
    return contains_any(
        text,
        PROMPT_INJECTION_TERMS,
    )


def count_matches(text: str, phrases: set[str]) -> int:
    lowered = text.lower()

    return sum(
        1
        for phrase in phrases
        if phrase in lowered
    )


def extract_domains(text: str) -> list[str]:
    domains: list[str] = []

    for url in URL_PATTERN.findall(text):
        normalized_url = url

        if not normalized_url.lower().startswith(
            ("http://", "https://")
        ):
            normalized_url = "https://" + normalized_url

        try:
            domain = (
                urlparse(normalized_url)
                .netloc
                .lower()
                .removeprefix("www.")
            )

            if domain:
                domains.append(domain)
        except ValueError:
            continue

    for domain in DOMAIN_PATTERN.findall(text):
        normalized = domain.lower().removeprefix("www.")

        if normalized not in domains:
            domains.append(normalized)

    return domains


def calculate_urgency_score(
    text: str,
    conversation_type: str,
) -> float:
    score = min(
        count_matches(text, URGENT_TERMS) * 0.22,
        0.66,
    )

    lowered = text.lower()

    if TIME_PATTERN.search(text):
        score += 0.08

    if DATE_PATTERN.search(text):
        score += 0.08

    if "now" in lowered:
        score += 0.12

    if "immediately" in lowered:
        score += 0.18

    if any(
        phrase in lowered
        for phrase in {
            "hospital",
            "clinic",
            "unwell",
            "emergency",
            "incident bridge",
            "payments are failing",
        }
    ):
        score += 0.30

    if conversation_type == "personal":
        score += 0.03

    return clamp(score)


def calculate_action_required_score(text: str) -> float:
    score = min(
        count_matches(text, ACTION_TERMS) * 0.18,
        0.72,
    )

    lowered = text.lower()

    if "please" in lowered:
        score += 0.08

    if DIRECT_MENTION_PATTERN.search(text):
        score += 0.08

    if TIME_PATTERN.search(text):
        score += 0.07

    if DATE_PATTERN.search(text):
        score += 0.05

    return clamp(score)


def calculate_promotion_score(
    text: str,
    conversation_type: str,
) -> float:
    score = min(
        count_matches(text, PROMOTION_TERMS) * 0.20,
        0.80,
    )

    if conversation_type == "business":
        score += 0.10

    if MONEY_PATTERN.search(text):
        score += 0.08

    if contains_any(text, SPAM_TERMS):
        score += 0.15

    return clamp(score)


def requests_sensitive_credentials(text: str) -> bool:
    """Detect requests to disclose authentication or financial secrets."""
    lowered = text.lower()

    request_phrases = {
        "share",
        "send",
        "reply with",
        "provide",
        "tell",
        "confirm",
        "enter",
        "submit",
        "batao",
        "bata do",
        "daal do",
        "share karo",
        "abhi confirm karo",
    }

    credential_present = (
        bool(LOGIN_CODE_PATTERN.search(text))
        or contains_any(
            text,
            {
                "password",
                "wallet pin",
                "card pin",
                "bank pin",
                "cvv",
                "bank details",
                "account number",
            },
        )
    )

    return credential_present and any(
        phrase in lowered
        for phrase in request_phrases
    )


def is_payment_message(text: str) -> bool:
    """Return true only for genuine billing or transaction context."""
    lowered = text.lower()

    if contains_any(text, PAYMENT_STRONG_TERMS):
        return True

    has_payment_noun = contains_any(
        text,
        {
            "payment",
            "invoice",
            "bill",
            "fee",
            "fees",
            "rent",
            "amount due",
            "overdue",
            "refund",
            "transaction",
            "upi",
        },
    )

    has_payment_action = contains_any(
        text,
        PAYMENT_ACTION_TERMS,
    )

    has_financial_context = (
        bool(MONEY_PATTERN.search(text))
        or "receipt" in lowered
        or "statement" in lowered
        or "wallet" in lowered
        or "banking app" in lowered
    )

    return has_payment_noun and (
        has_payment_action
        or has_financial_context
    )


def is_operationally_urgent(
    text: str,
    urgency_score: float,
) -> bool:
    """Detect urgent operational failures and immediate real-world actions."""
    if urgency_score >= 0.70:
        return True

    return contains_any(
        text,
        OPERATIONAL_URGENT_TERMS,
    )


def calculate_risk_score(
    text: str,
    conversation_type: str,
    forwarded_count: int,
    business_verified: bool,
    domain_matches_business: bool,
) -> float:
    lowered = text.lower()
    score = 0.0

    is_safety_warning = contains_any(
        text,
        SAFETY_WARNING_TERMS,
    )

    score += min(
        count_matches(text, SCAM_TERMS) * 0.28,
        0.70,
    )

    score += min(
        count_matches(text, SENSITIVE_TERMS) * 0.16,
        0.48,
    )

    sensitive_credential_request = (
        requests_sensitive_credentials(text)
    )

    if sensitive_credential_request and not is_safety_warning:
        score += 0.65

    if (
        "password" in lowered
        and any(
            phrase in lowered
            for phrase in {
                "share",
                "send",
                "provide",
                "verify",
            }
        )
        and not is_safety_warning
    ):
        score += 0.50

    if (
        "account number" in lowered
        and any(
            phrase in lowered
            for phrase in {
                "share",
                "send",
                "provide",
                "confirm",
            }
        )
    ):
        score += 0.35

    if is_safety_warning:
        score -= 0.25

    domains = extract_domains(text)

    if domains:
        score += 0.05

    if (
        conversation_type == "business"
        and not business_verified
    ):
        score += 0.12

    if (
        conversation_type == "business"
        and domains
        and not domain_matches_business
    ):
        score += 0.25

    if forwarded_count >= 3:
        score += 0.10

    if forwarded_count >= 8:
        score += 0.10

    if (
        contains_any(text, PAYMENT_TERMS)
        and contains_any(text, URGENT_TERMS)
        and conversation_type != "business"
    ):
        score += 0.15

    return clamp(score)


def infer_message_type(
    text: str,
    conversation_type: str,
    forwarded_count: int,
    urgency_score: float,
    promotion_score: float,
    risk_score: float,
) -> str:
    lowered = text.lower()

    credential_request = requests_sensitive_credentials(
        text
    )

    # Credential theft and strong scam evidence override all
    # ordinary semantic categories.
    if (
        risk_score >= HIGH_RISK_THRESHOLD
        or (credential_request and risk_score >= 0.55)
    ):
        return "scam"

    # Immediate operational or safety-critical messages must not
    # be reduced to payment merely because they mention payments.
    if (
        is_operationally_urgent(text, urgency_score)
        and not contains_any(text, PROMOTION_TERMS)
    ):
        return "urgent"

    # Transactional service updates are more specific than generic
    # billing language.
    if contains_any(text, BUSINESS_UPDATE_TERMS):
        return "business_update"

    # Academic, appointment and scheduling content should remain
    # events even when OCR includes words such as offer or fee.
    if contains_any(text, EVENT_TERMS):
        return "event"

    if is_payment_message(text):
        return "payment"

    if (
        contains_any(text, SPAM_TERMS)
        and promotion_score >= 0.45
    ):
        return "spam"

    if (
        promotion_score >= 0.40
        or contains_any(text, PROMOTION_TERMS)
    ):
        return "promotion"

    if (
        forwarded_count >= 2
        or contains_any(text, FORWARD_TERMS)
    ):
        return "forward"

    if any(
        lowered.startswith(greeting)
        for greeting in GREETING_TERMS
    ):
        return "greeting"

    if conversation_type == "personal":
        return "personal"

    if conversation_type == "business":
        return "business_update"

    return "unknown"


def parse_boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    normalized = normalize_text(value).lower()

    if normalized in {"true", "yes", "1", "verified"}:
        return True

    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return False


def get_business_context(
    row: dict[str, Any],
    dataset: Dataset,
) -> tuple[bool, bool]:
    business_id = normalize_text(row.get("business_id"))

    if not business_id:
        return False, True

    businesses = dataset.business_accounts

    matching = businesses.loc[
        businesses["business_id"]
        .astype(str)
        .eq(business_id)
    ]

    if matching.empty:
        return False, False

    business = matching.iloc[0]

    verified_value = business.get(
        "is_verified",
        business.get(
            "verified",
            business.get("business_verified", False),
        ),
    )

    verified = parse_boolean(verified_value)

    expected_domain = normalize_text(
        business.get(
            "official_domain",
            business.get(
                "domain",
                business.get("website_domain", ""),
            ),
        )
    ).lower()

    message_domains = extract_domains(
        normalize_text(row.get("combined_text"))
    )

    if not message_domains:
        domain_match = True
    elif not expected_domain:
        domain_match = False
    else:
        domain_match = any(
            domain == expected_domain
            or domain.endswith("." + expected_domain)
            for domain in message_domains
        )

    return verified, domain_match


def analyze_messages(
    dataset: Dataset,
    incoming_content: pd.DataFrame,
) -> pd.DataFrame:
    """Extract semantic, urgency, promotion and safety features."""

    messages = dataset.messages.copy()
    messages["message_id"] = messages["message_id"].astype(str)

    content = incoming_content.copy()
    content["message_id"] = content["message_id"].astype(str)

    merged = messages.merge(
        content[
            [
                "message_id",
                "combined_text",
                "media_quality",
            ]
        ],
        on="message_id",
        how="left",
        validate="one_to_one",
    )

    rows: list[dict[str, Any]] = []

    for row in merged.to_dict(orient="records"):
        text = normalize_text(row.get("combined_text"))

        conversation_type = normalize_text(
            row.get("conversation_type")
        ).lower()

        forwarded_count = int(
            pd.to_numeric(
                pd.Series([row.get("forwarded_count", 0)]),
                errors="coerce",
            )
            .fillna(0)
            .iloc[0]
        )

        business_verified, domain_match = (
            get_business_context(row, dataset)
        )

        urgency_score = calculate_urgency_score(
            text,
            conversation_type,
        )

        action_required_score = (
            calculate_action_required_score(text)
        )

        promotion_score = calculate_promotion_score(
            text,
            conversation_type,
        )

        risk_score = calculate_risk_score(
            text=text,
            conversation_type=conversation_type,
            forwarded_count=forwarded_count,
            business_verified=business_verified,
            domain_matches_business=domain_match,
        )

        message_type = infer_message_type(
            text=text,
            conversation_type=conversation_type,
            forwarded_count=forwarded_count,
            urgency_score=urgency_score,
            promotion_score=promotion_score,
            risk_score=risk_score,
        )

        if message_type not in ALLOWED_MESSAGE_TYPES:
            message_type = "unknown"

        domains = extract_domains(text)

        rows.append(
            {
                "message_id": str(row["message_id"]),
                "message_type": message_type,
                "urgency_score": urgency_score,
                "action_required_score": action_required_score,
                "promotion_score": promotion_score,
                "risk_score": risk_score,
                "direct_mention": int(
                    bool(DIRECT_MENTION_PATTERN.search(text))
                ),
                "deadline_detected": int(
                    bool(
                        DATE_PATTERN.search(text)
                        or TIME_PATTERN.search(text)
                    )
                ),
                "contains_url": int(bool(domains)),
                "contains_money": int(
                    bool(MONEY_PATTERN.search(text))
                ),
                "sensitive_request": int(
                    contains_any(text, SENSITIVE_TERMS)
                ),
                "prompt_injection_detected": int(
                    detect_prompt_injection(text)
                ),
                "repeated_forward": int(
                    forwarded_count >= 3
                ),
                "forwarded_count": forwarded_count,
                "business_verified": int(
                    business_verified
                ),
                "domain_match": int(domain_match),
                "extracted_domain": (
                    domains[0] if domains else ""
                ),
                "media_quality": float(
                    row.get("media_quality", 1.0)
                ),
            }
        )

    result = pd.DataFrame(rows)

    result.to_csv(
        CACHE_DIR / "message_analysis.csv",
        index=False,
    )

    return result



@dataclass
class RoutingContext:
    risk_score: float
    urgency_score: float
    relationship_score: float

    direct_mention: bool = False
    explicitly_blocked: bool = False
    is_promotion: bool = False
    promotion_opted_out: bool = False
    inside_quiet_hours: bool = False
    repeated_unwanted_score: float = 0.0
    group_muted: bool = False


@dataclass
class RoutingDecision:
    action: str
    policy_reason: str
    model_action: str


def choose_model_action(
    probabilities: dict[str, float],
) -> str:
    required_actions = {"notify", "digest", "mute"}

    missing = required_actions - set(probabilities)

    if missing:
        raise ValueError(
            f"Missing routing probabilities: {sorted(missing)}"
        )

    return max(
        probabilities,
        key=probabilities.get,
    )


def apply_routing_policy(
    probabilities: dict[str, float],
    context: RoutingContext,
) -> RoutingDecision:
    """Apply safety, urgency, relationship and interruption policies."""

    model_action = choose_model_action(probabilities)

    if context.risk_score >= HIGH_RISK_THRESHOLD:
        return RoutingDecision(
            action="mute",
            model_action=model_action,
            policy_reason=(
                "Strong scam or safety-risk signals override "
                "personalization."
            ),
        )

    if context.explicitly_blocked:
        return RoutingDecision(
            action="mute",
            model_action=model_action,
            policy_reason=(
                "The user explicitly blocked this source."
            ),
        )

    if (
        context.is_promotion
        and context.promotion_opted_out
    ):
        return RoutingDecision(
            action="mute",
            model_action=model_action,
            policy_reason=(
                "The user opted out of promotional messages."
            ),
        )

    if context.urgency_score >= HIGH_URGENCY_THRESHOLD:
        return RoutingDecision(
            action="notify",
            model_action=model_action,
            policy_reason=(
                "The message is sufficiently urgent to require "
                "an immediate notification."
            ),
        )

    if (
        context.direct_mention
        and context.urgency_score
        >= DIRECT_MENTION_URGENCY_THRESHOLD
    ):
        return RoutingDecision(
            action="notify",
            model_action=model_action,
            policy_reason=(
                "The user was directly mentioned in a "
                "time-sensitive message."
            ),
        )

    if (
        context.relationship_score
        >= HIGH_RELATIONSHIP_THRESHOLD
        and model_action == "mute"
        and context.repeated_unwanted_score < 0.80
    ):
        return RoutingDecision(
            action="digest",
            model_action=model_action,
            policy_reason=(
                "The message is not urgent, but the user "
                "regularly engages with this sender."
            ),
        )

    if (
        context.group_muted
        and model_action == "notify"
        and context.urgency_score < HIGH_URGENCY_THRESHOLD
    ):
        return RoutingDecision(
            action="digest",
            model_action=model_action,
            policy_reason=(
                "The group is muted, so this non-urgent message "
                "was moved to the digest."
            ),
        )

    if (
        context.inside_quiet_hours
        and model_action == "notify"
        and context.urgency_score < 0.85
    ):
        return RoutingDecision(
            action="digest",
            model_action=model_action,
            policy_reason=(
                "The message arrived during quiet hours and is "
                "not urgent enough to interrupt."
            ),
        )

    return RoutingDecision(
        action=model_action,
        model_action=model_action,
        policy_reason=(
            "The model decision required no policy adjustment."
        ),
    )
