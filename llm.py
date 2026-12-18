"""Groq LLM layer.

Rules enforced here:
* Only the fields a prompt needs are sent, after names / policy numbers / IDs are removed.
* The LLM never decides which documents are missing; that list is passed in from checker.py.
* Output is validated. Anything that looks like a decision or an accusation is discarded.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_PROMPT_VERSION = "v2"
MAX_DESCRIPTION_CHARS = 1200


class LLMError(RuntimeError):
    """A problem calling or validating the LLM. `fatal` means retrying other claims is pointless."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


# --------------------------------------------------------------------------- #
# Redaction (best effort, regex based) - applied before ANY text leaves the app
# --------------------------------------------------------------------------- #
_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
_REDACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[ID_NUMBER]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[ID_NUMBER]"),
    (re.compile(r"\b[A-Z]{2}[\s-]?\d{2}[\s-]?[A-Z]{1,3}[\s-]?\d{4}\b"), "[VEHICLE_NO]"),
    (re.compile(r"(?i)\b(?:policy|pol)\b[\s.:#-]*(?:no\.?|number|num)?[\s.:#-]*[A-Z0-9][A-Z0-9/-]{4,}"), "[POLICY_NO]"),
    (re.compile(r"\bPOL[-/][A-Z0-9/-]+\b"), "[POLICY_NO]"),
    (re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Dr|Shri|Smt)\.?\s+{_NAME}"), "[NAME]"),
    (re.compile(rf"(?i:\bmy name is|\bi am|\bthis is)\s+{_NAME}"), "[NAME]"),
    (re.compile(rf"\bI,\s+{_NAME}(?=,)"), "I, [NAME]"),
]


def redact(text: str) -> str:
    """Remove names, policy numbers and other identifiers from free text."""
    out = str(text or "")
    for pattern, repl in _REDACTIONS:
        out = pattern.sub(repl, out)
    return out.strip()


# --------------------------------------------------------------------------- #
# Output safety checks
# --------------------------------------------------------------------------- #
DECISION_WORDS = re.compile(
    r"\b(approv\w*|reject\w*|den(?:y|ied|ial)|declin\w*|settlement|payout|will be paid|eligible for payment)\b", re.I)
ACCUSATION_WORDS = re.compile(
    r"\b(fraud\w*|fake\w*|forg\w*|lying|lied|suspicious|dishonest\w*|misrepresent\w*|false claim|deceiv\w*)\b", re.I)


# --------------------------------------------------------------------------- #
# Prompts and client
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise LLMError(f"Prompt file not found: prompts/{name}.txt")
    return path.read_text(encoding="utf-8").strip()


def make_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key, timeout=30.0, max_retries=2)


def _chat_json(client, model: str, system: str, payload: dict, max_tokens: int = 600) -> dict:
    import groq

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except groq.AuthenticationError:
        raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.", fatal=True) from None
    except groq.RateLimitError:
        raise LLMError("Groq rate limit reached. Wait a minute and retry, or process fewer claims at a time.") from None
    except groq.APIConnectionError:
        raise LLMError("Could not reach Groq. Check the internet connection and try again.") from None
    except groq.APIStatusError as exc:
        hint = f" Check that the model name '{model}' is valid." if exc.status_code in (400, 404) else ""
        raise LLMError(f"Groq returned an error (HTTP {exc.status_code}).{hint}", fatal=exc.status_code in (400, 404)) from None

    content = (resp.choices[0].message.content or "").strip() if getattr(resp, "choices", None) else ""
    if not content:
        raise LLMError("Groq returned an empty response.")
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.M).strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise LLMError("The AI returned invalid JSON; try again.") from None
    if not isinstance(data, dict):
        raise LLMError("The AI returned an unexpected format; try again.")
    return data


# --------------------------------------------------------------------------- #
# Feature 1 + 3: two-line summary and date/description questions (one call)
# --------------------------------------------------------------------------- #
def _iso(value) -> str:
    return value.date().isoformat() if pd.notna(value) else "unknown"


def build_analysis_payload(claim: dict) -> dict:
    """The ONLY data sent for the analysis prompt: 4 short fields + redacted text."""
    return {
        "policy_type": claim["policy_type"],
        "incident_date": _iso(claim["incident_date"]),
        "filed_date": _iso(claim["filed_date"]),
        "rule_flags": list(claim.get("date_flags", [])),
        "description": redact(claim["description"])[:MAX_DESCRIPTION_CHARS],
    }


def _as_list(value) -> list[str]:
    if isinstance(value, str):
        value = [p for p in re.split(r"(?<=[.!?])\s+|\n", value) if p.strip()]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def validate_analysis(data: dict) -> dict:
    summary = _as_list(data.get("summary"))[:2]
    if len(summary) < 2:
        raise LLMError("The AI summary was not two lines; try again.")
    if any(DECISION_WORDS.search(s) for s in summary):
        raise LLMError("The AI summary contained decision language and was discarded; try again.")
    questions = [
        q for q in _as_list(data.get("questions"))
        if q.endswith("?") and not ACCUSATION_WORDS.search(q) and not DECISION_WORDS.search(q)
    ][:3]
    return {"summary": summary, "questions": questions}


def analyse_claim(client, model: str, claim: dict, version: str = DEFAULT_PROMPT_VERSION) -> dict:
    system = load_prompt(f"claim_analysis_{version}")
    data = _chat_json(client, model, system, build_analysis_payload(claim), max_tokens=400)
    return validate_analysis(data)


# --------------------------------------------------------------------------- #
# Feature 2: polite request for missing documents
# --------------------------------------------------------------------------- #
def template_request(claim_id: str, policy_type: str, missing_docs: list[str], reason: str = "") -> dict:
    """Safe fallback used when AI is unavailable or its draft fails a check."""
    bullets = "\n".join(f"- {d}" for d in missing_docs)
    body = (
        "Dear Claimant,\n\n"
        f"Thank you for submitting your {policy_type.lower()} insurance claim (reference {claim_id}). "
        "To continue our review, we would be grateful if you could share the following document(s):\n\n"
        f"{bullets}\n\n"
        "Please send them at your earliest convenience. If you have already sent any of these, "
        "kindly let us know and we will check our records.\n\n"
        "Regards,\nClaims Team"
    )
    source = "Template" + (f" ({reason})" if reason else "")
    return {"subject": f"Documents needed for claim {claim_id}", "body": body, "source": source}


def draft_request(client, model: str, claim_id: str, policy_type: str, missing_docs: list[str]) -> dict:
    """Ask the LLM to write the message. Missing docs come from the rules table, not the LLM."""
    payload = {"policy_type": policy_type, "missing_documents": missing_docs}
    data = _chat_json(client, model, load_prompt("request_draft"), payload, max_tokens=500)

    subject = str(data.get("subject", "")).strip()
    body = str(data.get("body", "")).strip()
    text = f"{subject}\n{body}"
    if not subject or not body:
        return template_request(claim_id, policy_type, missing_docs, "AI draft was incomplete")
    if DECISION_WORDS.search(text) or ACCUSATION_WORDS.search(text):
        return template_request(claim_id, policy_type, missing_docs, "AI draft failed the safe-wording check")
    lowered = text.lower()
    if any(doc.lower() not in lowered for doc in missing_docs):
        return template_request(claim_id, policy_type, missing_docs, "AI draft did not list every missing document")

    fill = lambda s: s.replace("[CLAIM_ID]", claim_id)  # noqa: E731
    return {"subject": fill(subject), "body": fill(body), "source": "AI draft"}
