"""Rule-based completeness checks for insurance claims.

Everything in this module is deterministic Python / pandas. The LLM is never
involved here: required documents, statuses, counts and totals all come from
this file, and nothing in it approves or rejects a claim.
"""
from __future__ import annotations

import io
import re
from datetime import date

import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration (edit these tables to change the business rules)
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = [
    "claim_id",
    "policy_type",
    "claim_amount",
    "incident_date",
    "filed_date",
    "documents",
    "description",
]
STATUSES = ["Complete", "Incomplete", "Needs Attention"]
MAX_ROWS = 5000
MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LATE_DAYS = 90

# The rules table: documents required for every claim of a policy type.
REQUIRED_DOCUMENTS: dict[str, list[str]] = {
    "Motor": [
        "Claim Form", "Policy Copy", "RC Copy",
        "Driving Licence", "Repair Estimate", "Damage Photos",
    ],
    "Health": [
        "Claim Form", "Policy Copy", "ID Proof",
        "Hospital Bills", "Discharge Summary", "Doctor Prescription",
    ],
    "Home": [
        "Claim Form", "Policy Copy", "Ownership Proof",
        "Damage Photos", "Repair Estimate",
    ],
}

# Extra document required for any policy type when the claim is high value.
HIGH_VALUE_THRESHOLD = 500_000  # INR
HIGH_VALUE_EXTRA_DOCS = ["PAN Card"]

# Different spellings that count as the same document.
DOCUMENT_ALIASES: dict[str, list[str]] = {
    "Claim Form": ["form", "claimform"],
    "Policy Copy": ["policy", "policy document", "policy doc"],
    "RC Copy": ["rc", "rc book", "registration certificate", "vehicle registration"],
    "Driving Licence": ["dl", "driving license", "license", "licence"],
    "Repair Estimate": ["estimate", "repair quote", "garage estimate"],
    "Damage Photos": ["photos", "photo", "damage photo", "damage pictures"],
    "ID Proof": ["id", "aadhaar", "aadhar", "identity proof"],
    "Hospital Bills": ["bills", "hospital bill", "medical bills"],
    "Discharge Summary": ["discharge", "discharge report"],
    "Doctor Prescription": ["prescription", "rx"],
    "Ownership Proof": ["ownership", "property papers", "sale deed"],
    "PAN Card": ["pan"],
}


class ClaimsFileError(ValueError):
    """Raised with a user-friendly message when the uploaded file is unusable."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


_LOOKUP: dict[str, str] = {}
for _canon, _aliases in DOCUMENT_ALIASES.items():
    for _name in [_canon, *_aliases]:
        _LOOKUP[_norm(_name)] = _canon


def parse_documents(cell: str) -> tuple[set[str], list[str]]:
    """Split a semicolon-separated cell into (recognised canonical names, unrecognised)."""
    recognised: set[str] = set()
    unrecognised: list[str] = []
    for token in str(cell or "").split(";"):
        token = token.strip()
        if not token:
            continue
        canon = _LOOKUP.get(_norm(token))
        if canon:
            recognised.add(canon)
        else:
            unrecognised.append(token)
    return recognised, unrecognised


def required_documents(policy_type: str, amount: float | None = None) -> list[str]:
    """Documents required for a policy type (and claim amount) from the rules table."""
    docs = list(REQUIRED_DOCUMENTS.get(policy_type, []))
    if docs and amount is not None and pd.notna(amount) and amount >= HIGH_VALUE_THRESHOLD:
        docs += [d for d in HIGH_VALUE_EXTRA_DOCS if d not in docs]
    return docs


def date_flags(incident, filed, today: pd.Timestamp, late_days: int) -> list[str]:
    """Rule-based date problems, phrased neutrally for a human reviewer."""
    flags: list[str] = []
    if pd.isna(incident):
        flags.append("Incident date is missing or not a valid date")
    elif incident > today:
        flags.append("Incident date is in the future")
    if pd.isna(filed):
        flags.append("Filed date is missing or not a valid date")
    elif filed > today:
        flags.append("Filed date is in the future")
    if pd.notna(incident) and pd.notna(filed):
        gap = (filed - incident).days
        if gap < 0:
            flags.append(f"Filed date is {-gap} day(s) before the incident date")
        elif gap > late_days:
            flags.append(
                f"Claim was filed {gap} days after the incident (review threshold: {late_days} days)"
            )
    return flags


def _to_date(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.where(cleaned != "")
    # ISO dates (2026-03-05) are parsed strictly; anything else is read day-first (05/03/2026).
    parsed = pd.to_datetime(cleaned, errors="coerce", format="ISO8601")
    rest = parsed.isna() & cleaned.notna()
    if rest.any():
        parsed[rest] = pd.to_datetime(cleaned[rest], errors="coerce", dayfirst=True, format="mixed")
    return parsed


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #
def read_claims(data: bytes) -> pd.DataFrame:
    """Parse and validate uploaded CSV bytes. Raises ClaimsFileError with a clear message."""
    if not data or not data.strip():
        raise ClaimsFileError("The file is empty. Please upload a CSV with a header row and claim rows.")
    if len(data) > MAX_BYTES:
        raise ClaimsFileError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB. Please upload a smaller file.")
    try:
        try:
            df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="latin-1")
    except pd.errors.EmptyDataError:
        raise ClaimsFileError("The file has no data. Please upload a CSV with a header row and claim rows.") from None
    except (pd.errors.ParserError, ValueError) as exc:
        raise ClaimsFileError(f"This does not look like a valid CSV file ({exc}).") from None

    df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ClaimsFileError(
            "Wrong file format. Missing required column(s): "
            + ", ".join(missing)
            + ". Expected columns: "
            + ", ".join(REQUIRED_COLUMNS)
            + "."
        )
    if df.empty:
        raise ClaimsFileError("The file has headers but no claim rows.")
    if len(df) > MAX_ROWS:
        raise ClaimsFileError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    return df[REQUIRED_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(df: pd.DataFrame, today=None, late_days: int = DEFAULT_LATE_DAYS) -> pd.DataFrame:
    """Return one row per claim with status, missing documents and review flags.

    Status meaning (completeness only - never a claim decision):
      Complete         all required documents present and no data issues
      Incomplete       one or more required documents missing
      Needs Attention  data issues a person should look at (dates, amount, policy type, ...)
    """
    today = pd.Timestamp(today or date.today()).normalize()
    d = df.copy()
    d["claim_id"] = d["claim_id"].astype(str).str.strip()
    d["policy_type"] = d["policy_type"].astype(str).str.strip().str.title()
    amount_text = d["claim_amount"].astype(str).str.replace(r"(?i)rs\.?|inr|[₹,\s]", "", regex=True)
    d["claim_amount"] = pd.to_numeric(amount_text, errors="coerce")
    d["incident_date"] = _to_date(d["incident_date"])
    d["filed_date"] = _to_date(d["filed_date"])
    dup_mask = d["claim_id"].duplicated(keep=False) & (d["claim_id"] != "")

    rows = []
    for cid, ptype, amt, inc, fil, docs, desc, dup in zip(
        d["claim_id"], d["policy_type"], d["claim_amount"], d["incident_date"],
        d["filed_date"], d["documents"], d["description"], dup_mask,
    ):
        present, unrecognised = parse_documents(docs)
        required = required_documents(ptype, amt)
        missing = [doc for doc in required if doc not in present]
        dflags = date_flags(inc, fil, today, late_days)

        flags: list[str] = []
        if not cid:
            flags.append("Claim ID is missing")
        if dup:
            flags.append("Claim ID appears more than once in the file")
        if ptype not in REQUIRED_DOCUMENTS:
            flags.append(f"Unknown policy type '{ptype}'; required documents cannot be checked")
        if pd.isna(amt) or amt <= 0:
            flags.append("Claim amount is missing or not a positive number")
        flags += dflags
        if len(str(desc).strip()) < 15:
            flags.append("Description is missing or very short")

        status = "Needs Attention" if flags else ("Incomplete" if missing else "Complete")
        rows.append({
            "claim_id": cid, "policy_type": ptype, "claim_amount": amt,
            "incident_date": inc, "filed_date": fil, "status": status,
            "missing_documents": missing, "missing_count": len(missing),
            "flags": flags, "date_flags": dflags,
            "unrecognised_documents": unrecognised,
            "documents": docs, "description": desc,
        })
    return pd.DataFrame(rows)


def summarise(result: pd.DataFrame) -> dict:
    """All headline numbers, computed with pandas (never by the LLM)."""
    counts = result["status"].value_counts().reindex(STATUSES, fill_value=0)
    open_mask = result["status"] != "Complete"
    return {
        "total": int(len(result)),
        "complete": int(counts["Complete"]),
        "incomplete": int(counts["Incomplete"]),
        "attention": int(counts["Needs Attention"]),
        "open_value": float(result.loc[open_mask, "claim_amount"].sum()),
        "avg_missing": 0.0 if not (result["missing_count"] > 0).any()
        else float(result.loc[result["missing_count"] > 0, "missing_count"].mean()),
    }


def to_export(result: pd.DataFrame) -> pd.DataFrame:
    """Flat, CSV-friendly version of the results table."""
    out = result.drop(columns=["description", "date_flags"]).copy()
    for col in ["missing_documents", "flags", "unrecognised_documents"]:
        out[col] = out[col].map("; ".join)
    for col in ["incident_date", "filed_date"]:
        out[col] = out[col].dt.strftime("%Y-%m-%d")
    return out
