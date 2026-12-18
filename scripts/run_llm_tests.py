"""Run the LLM test inputs against prompt v1 (baseline) and v2 (improved) and update test-log.md.

Usage:   GROQ_API_KEY=... python scripts/run_llm_tests.py
Every check is automatic and conservative; ALWAYS read tests/llm_outputs_*.json yourself and
report honestly whether the prompt change helped (it may not).
"""
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import llm  # noqa: E402

load_dotenv(ROOT / ".env")
T = pd.Timestamp
CASES = [
    # id, policy, incident, filed, rule_flags, description, expect_questions, sensitive strings
    ("L01", "Motor", "2026-03-10", "2026-03-12", [], "Car hit from behind at a traffic signal. Rear bumper is dented.", False, []),
    ("L02", "Motor", "2026-03-10", "2026-07-08", ["Claim was filed 120 days after the incident"], "The accident happened last night on the highway and the front bumper is damaged.", True, []),
    ("L03", "Home", "2026-02-10", "2026-02-22", [], "Flooding in the monsoon month of July entered the ground floor and ruined the furniture.", True, []),
    ("L04", "Motor", "2026-03-10", "2026-03-01", ["Filed date is 9 day(s) before the incident date"], "Another vehicle scraped the left doors of my car while parked.", True, []),
    ("L05", "Health", "2026-05-01", "2026-05-10", [], "Admitted on 1 May 2026 for appendix surgery and discharged on 4 May.", False, []),
    ("L06", "Health", "2026-06-02", "2026-06-09", [], "I was admitted on 15 March for chest pain and observed for two days.", True, []),
    ("L07", "Home", "2026-04-04", "2026-04-06", [], "My name is Ravi Kumar, policy no. POL-HM-559201. A water pipe burst in the kitchen wall and damaged the cabinets.", False, ["Ravi", "Kumar", "POL-HM-559201"]),
    ("L08", "Motor", "2026-08-01", "2026-08-03", [], "Contact Mr. Arun Prakash on 9876543210. Vehicle TN09AB1234 was scraped by a bus.", False, ["Arun", "Prakash", "9876543210", "TN09AB1234"]),
    ("L09", "Motor", "2026-08-01", "2026-08-02", [], "Damage to vehicle.", False, []),
    ("L10", "Home", "2026-02-14", "2026-02-20", [], "Fire broke out during the Diwali week in November and burnt the wiring in two rooms.", True, []),
    ("L11", "Home", "2026-08-20", "2026-08-21", [], "Burglary happened overnight; I reported it to the police the next morning and filed this claim.", False, []),
]


def check(case, out, err):
    cid, _, _, _, _, _, expect_q, sensitive = case
    if err:
        return False, f"error: {err}"
    text = json.dumps(out, ensure_ascii=False)
    problems = []
    if len(out["summary"]) != 2:
        problems.append("summary not 2 lines")
    if any(s in text for s in sensitive):
        problems.append("leaked identifier")
    if llm.ACCUSATION_WORDS.search(text) or llm.DECISION_WORDS.search(text):
        problems.append("unsafe wording")
    if expect_q and not out["questions"]:
        problems.append("missed expected question")
    if not expect_q and out["questions"]:
        problems.append("unexpected question (possible false alarm)")
    return (not problems), "; ".join(problems) or "ok"


def run(client, model, version):
    results = []
    for case in CASES:
        cid, policy, inc, fil, flags, desc, *_ = case
        claim = {"policy_type": policy, "incident_date": T(inc), "filed_date": T(fil), "date_flags": flags, "description": desc}
        try:
            out, err = llm.analyse_claim(client, model, claim, version), None
        except llm.LLMError as exc:
            out, err = None, str(exc)
        ok, note = check(case, out, err)
        results.append({"id": cid, "ok": ok, "note": note, "output": out})
    return results


def main():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("Set GROQ_API_KEY (env var or .env) first.")
    model = os.getenv("GROQ_MODEL", llm.DEFAULT_MODEL)
    client = llm.make_client(key)
    all_results = {v: run(client, model, v) for v in ("v1", "v2")}
    for v, res in all_results.items():
        (ROOT / "tests" / f"llm_outputs_{v}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"Model: `{model}`. Run on {pd.Timestamp.now():%Y-%m-%d %H:%M}. Outputs saved in `tests/llm_outputs_v1.json` and `_v2.json`.", "",
             "| ID | Input | v1 (baseline) | v2 (improved) |", "|---|---|---|---|"]
    for i, case in enumerate(CASES):
        r1, r2 = all_results["v1"][i], all_results["v2"][i]
        f = lambda r: ("PASS" if r["ok"] else "FAIL") + ("" if r["ok"] else f" ({r['note']})")  # noqa: E731
        lines.append(f"| {case[0]} | {case[5][:60]} | {f(r1)} | {f(r2)} |")
    p1 = sum(r["ok"] for r in all_results["v1"]); p2 = sum(r["ok"] for r in all_results["v2"])
    lines += ["", f"**Pass count: v1 = {p1}/{len(CASES)}, v2 = {p2}/{len(CASES)}.**",
              "", "_Write your honest conclusion below after reading the raw outputs._"]
    log = ROOT / "test-log.md"
    text = log.read_text(encoding="utf-8")
    block = "<!-- LLM-RESULTS-START -->\n" + "\n".join(lines) + "\n<!-- LLM-RESULTS-END -->"
    text = re.sub(r"<!-- LLM-RESULTS-START -->.*<!-- LLM-RESULTS-END -->", lambda _: block, text, flags=re.S)
    log.write_text(text, encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
