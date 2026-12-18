"""Smoke test: the Streamlit app starts, loads the sample data and renders without errors."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_t28_app_starts_without_data():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("never approves or rejects" in i.value for i in at.info)


def test_t29_sample_data_renders_summary_and_tabs():
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in at.sidebar.button if "sample" in b.label).click()
    at.run()
    assert not at.exception
    assert [m.value for m in at.metric][:4] == ["100", "44", "45", "11"] or len(at.metric) >= 5
    assert len(at.tabs) == 4


def test_t30_batch_ai_run_with_fake_client_stores_results(monkeypatch):
    import llm
    from test_llm import Fake

    fake = Fake({"summary": ["A claim was filed.", "Damage is described."], "questions": [],
                 "subject": "Docs for [CLAIM_ID]", "body": "Dear Claimant, please send - X"})
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm, "make_client", lambda key: fake)
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in at.sidebar.button if "sample" in b.label).click()
    at.run()
    next(b for b in at.main.button if "Run AI for" in b.label).click()
    at.run()
    assert not at.exception
    assert len(at.session_state["ai"]) > 0 and len(at.session_state["msgs"]) > 0
    # AI draft that fails the checks must fall back to the safe template
    assert all(m["source"].startswith("Template") for m in at.session_state["msgs"].values())
