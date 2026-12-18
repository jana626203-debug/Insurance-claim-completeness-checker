"""Rule-based tests (no network, no LLM). Run: pytest -v"""
import pandas as pd
import pytest

import checker

TODAY = "2026-12-18"
HEADER = "claim_id,policy_type,claim_amount,incident_date,filed_date,documents,description\n"
DESC = "Car was hit from behind at a signal and the bumper is damaged."
MOTOR_ALL = "Claim Form; Policy Copy; RC Copy; Driving Licence; Repair Estimate; Damage Photos"


def one(policy="Motor", amount="50000", inc="2026-03-01", fil="2026-03-05", docs=MOTOR_ALL, desc=DESC, cid="C1"):
    csv = HEADER + f'{cid},{policy},"{amount}",{inc},{fil},"{docs}","{desc}"\n'
    return checker.evaluate(checker.read_claims(csv.encode()), today=TODAY).iloc[0]


def test_t01_all_documents_present_is_complete():
    r = one()
    assert r["status"] == "Complete" and r["missing_documents"] == [] and r["flags"] == []


def test_t02_missing_documents_come_from_rules_table():
    r = one(docs="Claim Form; Policy Copy")
    assert r["status"] == "Incomplete"
    assert r["missing_documents"] == ["RC Copy", "Driving Licence", "Repair Estimate", "Damage Photos"]


def test_t03_filed_before_incident_needs_attention():
    r = one(inc="2026-03-10", fil="2026-03-01")
    assert r["status"] == "Needs Attention"
    assert any("before the incident date" in f for f in r["flags"])


def test_t04_every_policy_type_uses_its_own_rules():
    health = one(policy="Health", docs="Claim Form; Policy Copy; ID Proof")
    home = one(policy="Home", docs="Claim Form")
    assert health["missing_documents"] == ["Hospital Bills", "Discharge Summary", "Doctor Prescription"]
    assert home["missing_documents"] == ["Policy Copy", "Ownership Proof", "Damage Photos", "Repair Estimate"]


def test_t05_document_aliases_and_case_are_matched():
    r = one(docs="claim_form; POLICY; rc; DL; estimate; Photos")
    assert r["status"] == "Complete"


def test_t06_high_value_claim_requires_pan_card():
    r = one(amount="600000")
    assert r["missing_documents"] == ["PAN Card"] and r["status"] == "Incomplete"
    assert one(amount="600000", docs=MOTOR_ALL + "; PAN")["status"] == "Complete"


def test_t07_unknown_policy_type_needs_attention_not_guessed():
    r = one(policy="Travel")
    assert r["status"] == "Needs Attention" and r["missing_documents"] == []


def test_t08_late_filing_is_flagged_for_review():
    r = one(inc="2026-01-01", fil="2026-06-01")
    assert r["status"] == "Needs Attention" and any("days after the incident" in f for f in r["flags"])


def test_t09_bad_amount_and_dates_are_flagged_not_crashed():
    r = one(amount="abc", inc="not a date")
    assert r["status"] == "Needs Attention"
    assert any("amount" in f for f in r["flags"]) and any("Incident date" in f for f in r["flags"])


def test_t10_date_formats_iso_and_day_first():
    r = one(inc="05/03/2026", fil="2026-03-07")
    assert r["incident_date"] == pd.Timestamp("2026-03-05") and r["filed_date"] == pd.Timestamp("2026-03-07")


def test_t11_rupee_symbols_and_commas_in_amount():
    assert one(amount="₹1,20,000")["claim_amount"] == 120000


def test_t12_empty_file_gives_clear_error():
    with pytest.raises(checker.ClaimsFileError, match="empty"):
        checker.read_claims(b"")


def test_t13_wrong_columns_give_clear_error():
    with pytest.raises(checker.ClaimsFileError, match="Missing required column"):
        checker.read_claims(b"a,b\n1,2\n")


def test_t14_header_only_file_gives_clear_error():
    with pytest.raises(checker.ClaimsFileError, match="no claim rows"):
        checker.read_claims(HEADER.encode())


def test_t15_duplicate_claim_ids_flagged():
    csv = HEADER + f'X,Motor,1000,2026-03-01,2026-03-02,"{MOTOR_ALL}","{DESC}"\n' * 2
    res = checker.evaluate(checker.read_claims(csv.encode()), today=TODAY)
    assert (res["status"] == "Needs Attention").all()


def test_t16_summary_numbers_computed_with_pandas():
    raw = checker.read_claims(open("data/claims.csv", "rb").read())
    res = checker.evaluate(raw, today=TODAY)
    s = checker.summarise(res)
    assert s["total"] == 100 == s["complete"] + s["incomplete"] + s["attention"]
    assert s["open_value"] == res.loc[res["status"] != "Complete", "claim_amount"].sum()


def test_t17_sample_csv_has_required_edge_cases():
    raw = checker.read_claims(open("data/claims.csv", "rb").read())
    res = checker.evaluate(raw, today=TODAY)
    assert len(raw) >= 80
    assert (res["status"] == "Complete").any()  # a claim with every document present
    assert res["date_flags"].map(lambda f: any("before the incident" in x for x in f)).any()


def test_t18_status_never_contains_decision_words():
    raw = checker.read_claims(open("data/claims.csv", "rb").read())
    res = checker.evaluate(raw, today=TODAY)
    assert set(res["status"]) <= set(checker.STATUSES)
