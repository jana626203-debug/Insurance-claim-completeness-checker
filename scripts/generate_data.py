"""Generate the synthetic sample dataset (data/claims.csv). Fully fictional; no real data.

Usage:  python scripts/generate_data.py
Deterministic (seeded) so the sample file and test-log stay reproducible.
"""
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import checker  # noqa: E402

rng = random.Random(52)
N = 100

DESCRIPTIONS = {
    "Motor": [
        "My car was hit from behind at a traffic signal. The rear bumper and boot door are dented.",
        "A two-wheeler skidded on a wet road and the front fork and headlamp were damaged.",
        "While parked outside the office, another vehicle scraped the left doors of my car.",
        "A tree branch fell on the car during heavy wind and cracked the windshield.",
        "The car collided with a stray cow on the highway; bonnet and radiator are damaged.",
    ],
    "Health": [
        "Admitted to the hospital with severe abdominal pain and underwent appendix surgery. Discharged after three days.",
        "Hospitalised with dengue fever and treated for five days with IV fluids.",
        "Fractured wrist after a fall at home; surgery and plaster were done as a day-care procedure.",
        "Admitted for chest pain; angiography was performed and the patient was observed for two days.",
        "Treated for a kidney stone with laser lithotripsy and discharged the next day.",
    ],
    "Home": [
        "A water pipe burst in the kitchen wall and damaged the wooden cabinets and flooring.",
        "A short circuit caused a small fire in the living room; curtains and the sofa were burnt.",
        "Heavy rain caused the roof to leak and the bedroom ceiling plaster has fallen.",
        "A burglary took place while we were away; the main door lock was broken and jewellery is missing.",
        "The compound wall collapsed after continuous rain and damaged the gate.",
    ],
}
# Descriptions whose timing words conflict with the dates (for the AI date check).
MISMATCH = [
    ("Motor", "The accident happened last night on the highway and the front bumper is damaged.", 130),
    ("Home", "Flooding in the monsoon month of July entered the ground floor and ruined the furniture.", 12),
    ("Health", "I was admitted yesterday for fever and discharged today after observation.", 75),
    ("Home", "Fire broke out during the Diwali week and burnt the wiring in two rooms.", 9),
    ("Motor", "The collision took place this morning and I am filing the claim immediately.", 105),
]
# Synthetic personal details to exercise redaction.
PII_PREFIX = [
    "My name is Ravi Kumar and my policy no. POL-MT-48291. ",
    "I, Meena Iyer, holding policy number HLT-558120, want to claim. ",
    "Contact Mr. Arun Prakash on 9876543210. Vehicle TN09AB1234. ",
    "This is Priya Nair, policy POL-HM-559201. ",
]
SPECIAL = {  # row index -> scenario
    7: "filed_before", 41: "filed_before", 78: "filed_before",
    12: "late", 55: "late", 90: "late",
    5: "unknown_policy", 33: "bad_amount", 66: "missing_dates",
}

DOC_ALIAS = {c: a for c, a in checker.DOCUMENT_ALIASES.items()}


def render_docs(docs):
    out = []
    for d in docs:
        if rng.random() < 0.3 and DOC_ALIAS.get(d):
            out.append(rng.choice(DOC_ALIAS[d]).upper() if rng.random() < 0.3 else rng.choice(DOC_ALIAS[d]))
        else:
            out.append(d)
    return "; ".join(out)


rows = []
mismatch_slots = {3: 0, 21: 1, 38: 2, 60: 3, 84: 4}
for i in range(N):
    cid = f"CLM-{1001 + i}"
    ptype = rng.choices(["Motor", "Health", "Home"], weights=[40, 35, 25])[0]
    desc = rng.choice(DESCRIPTIONS[ptype])
    amount = {"Motor": rng.randint(15, 450), "Health": rng.randint(20, 800), "Home": rng.randint(30, 1200)}[ptype] * 1000
    incident = date(2025, 1, 1) + timedelta(days=rng.randint(0, 600))
    filed = incident + timedelta(days=rng.randint(1, 30))
    scenario = SPECIAL.get(i)

    if i in mismatch_slots:
        ptype, desc, delay = MISMATCH[mismatch_slots[i]]
        if "July" in desc:
            incident = date(2026, 2, 10)
        filed = incident + timedelta(days=delay)
        scenario = scenario or "mismatch"
    if i in (2, 18, 47, 72):
        desc = rng.choice(PII_PREFIX) + desc

    required = checker.required_documents(ptype, amount)
    present = list(required)
    roll = rng.random()
    if scenario in (None, "mismatch"):
        if roll > 0.45:  # ~55% of claims are missing something
            present = [d for d in present if rng.random() > 0.35] if roll < 0.9 else present[:2]
            if len(present) == len(required):
                present = present[:-1]

    if scenario == "filed_before":
        filed = incident - timedelta(days=rng.randint(2, 20))
    elif scenario == "late":
        filed = incident + timedelta(days=rng.randint(120, 250))
    elif scenario == "unknown_policy":
        ptype = "Travel"
    elif scenario == "bad_amount":
        amount = ""
    elif scenario == "missing_dates":
        incident = None

    rows.append({
        "claim_id": cid,
        "policy_type": ptype,
        "claim_amount": amount,
        "incident_date": incident.isoformat() if incident else "",
        "filed_date": filed.isoformat(),
        "documents": render_docs(present),
        "description": desc,
    })

# Edge cases the assignment asks for: make sure a fully complete row exists and is clean.
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "claims.csv", index=False)
print(f"Wrote {len(df)} rows to data/claims.csv")
