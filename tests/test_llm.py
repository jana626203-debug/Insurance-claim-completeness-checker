"""LLM-layer tests using a fake Groq client (no network)."""
import json
import types

import pandas as pd
import pytest

import llm

CLAIM = {
    "policy_type": "Motor", "incident_date": pd.Timestamp("2026-03-01"), "filed_date": pd.Timestamp("2026-07-01"),
    "date_flags": ["Claim was filed 122 days after the incident"],
    "description": "My name is Ravi Kumar, policy no. POL-MT-48291. Phone 9876543210, vehicle TN09AB1234. Accident last night.",
}


class Fake:
    def __init__(self, content):
        self.calls = []

        def create(**kw):
            self.calls.append(kw)
            msg = types.SimpleNamespace(content=content if isinstance(content, str) else json.dumps(content))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))


def test_t19_redaction_removes_identifiers():
    out = llm.redact(CLAIM["description"])
    for secret in ["Ravi", "Kumar", "POL-MT-48291", "9876543210", "TN09AB1234"]:
        assert secret not in out
    assert "Accident last night" in out


def test_t20_only_needed_fields_are_sent_and_redacted():
    fake = Fake({"summary": ["A car accident occurred.", "Damage is described."], "questions": []})
    llm.analyse_claim(fake, "m", CLAIM)
    sent = fake.calls[0]["messages"][1]["content"]
    assert set(json.loads(sent)) == {"policy_type", "incident_date", "filed_date", "rule_flags", "description"}
    assert "Ravi" not in sent and "POL-MT" not in sent


def test_t21_valid_analysis_is_accepted_and_questions_kept():
    fake = Fake({"summary": ["Line one.", "Line two."], "questions": ["Could the date be confirmed?"]})
    out = llm.analyse_claim(fake, "m", CLAIM)
    assert out["summary"] == ["Line one.", "Line two."] and out["questions"] == ["Could the date be confirmed?"]


def test_t22_accusatory_or_non_question_items_are_dropped():
    fake = Fake({"summary": ["A.", "B."], "questions": ["This looks like fraud?", "Dates differ.", "Could you confirm the date?"]})
    assert llm.analyse_claim(fake, "m", CLAIM)["questions"] == ["Could you confirm the date?"]


def test_t23_decision_language_in_summary_is_rejected():
    fake = Fake({"summary": ["The claim should be approved.", "B."], "questions": []})
    with pytest.raises(llm.LLMError):
        llm.analyse_claim(fake, "m", CLAIM)


def test_t24_invalid_json_gives_clear_error():
    with pytest.raises(llm.LLMError, match="invalid JSON"):
        llm.analyse_claim(Fake("not json at all"), "m", CLAIM)


def test_t25_message_lists_all_missing_docs_and_fills_claim_id():
    docs = ["RC Copy", "Damage Photos"]
    body = "Dear Claimant,\nRef [CLAIM_ID]\n- RC Copy\n- Damage Photos\nRegards,\nClaims Team"
    out = llm.draft_request(Fake({"subject": "Documents for [CLAIM_ID]", "body": body}), "m", "CLM-1", "Motor", docs)
    assert out["source"] == "AI draft" and "CLM-1" in out["body"] and "[CLAIM_ID]" not in out["subject"]


def test_t26_unsafe_or_incomplete_ai_message_falls_back_to_template():
    docs = ["RC Copy", "Damage Photos"]
    bad = Fake({"subject": "Update", "body": "Your claim is rejected. - RC Copy - Damage Photos"})
    assert llm.draft_request(bad, "m", "C1", "Motor", docs)["source"].startswith("Template")
    partial = Fake({"subject": "Docs", "body": "Dear Claimant, please send - RC Copy"})
    assert llm.draft_request(partial, "m", "C1", "Motor", docs)["source"].startswith("Template")


def test_t27_template_contains_every_document_and_no_decision_words():
    t = llm.template_request("C9", "Health", ["ID Proof", "Hospital Bills"])
    assert "ID Proof" in t["body"] and "Hospital Bills" in t["body"]
    assert not llm.DECISION_WORDS.search(t["body"]) and not llm.ACCUSATION_WORDS.search(t["body"])
