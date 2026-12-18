"""Insurance Claim Completeness Checker (Streamlit).

Reports completeness only. It never approves or rejects a claim; a human decides.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import os
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import checker
import llm

load_dotenv()
ROOT = Path(__file__).parent
SAMPLE_PATH = ROOT / "data" / "claims.csv"
ICON = {"Complete": "✅ Complete", "Incomplete": "📄 Incomplete", "Needs Attention": "⚠️ Needs Attention"}
PRIORITY = {"Needs Attention": 0, "Incomplete": 1, "Complete": 2}
WORKERS = 3  # parallel Groq calls; kept low to respect free-tier rate limits

st.set_page_config(page_title="Claim Completeness Checker", page_icon="📋", layout="wide")
st.session_state.setdefault("ai", {})
st.session_state.setdefault("msgs", {})  # durable message drafts (widget state is dropped when a widget is not rendered)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_secret(name: str, default: str = "") -> str:
    """Read from Streamlit secrets first, then the environment / .env file."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file configured
        value = None
    return str(value) if value else os.getenv(name, default)


@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    return llm.make_client(api_key)


@st.cache_data(show_spinner="Checking claims…")
def run_checks(data: bytes, late_days: int, today: str):
    raw = checker.read_claims(data)
    return raw, checker.evaluate(raw, today=today, late_days=late_days)


def money(value) -> str:
    return f"₹{value:,.0f}" if pd.notna(value) else "—"


def day(value) -> str:
    return value.strftime("%d %b %Y") if pd.notna(value) else "—"


def generate_for_claim(client, model: str, version: str, row: dict) -> dict:
    """Pure function (no Streamlit calls) so it can run in worker threads."""
    out = {"summary": None, "questions": [], "message": None, "errors": [], "fatal": False}
    try:
        out.update(llm.analyse_claim(client, model, row, version))
    except llm.LLMError as exc:
        out["errors"].append(f"AI review: {exc}")
        out["fatal"] = exc.fatal
    except Exception as exc:  # never let one claim break the batch
        out["errors"].append(f"AI review failed unexpectedly: {exc}")
    if row["missing_documents"] and not out["fatal"]:
        try:
            out["message"] = llm.draft_request(client, model, row["claim_id"], row["policy_type"], row["missing_documents"])
        except llm.LLMError as exc:
            out["errors"].append(f"Message draft: {exc} A standard template is shown instead.")
            out["message"] = llm.template_request(row["claim_id"], row["policy_type"], row["missing_documents"])
            out["fatal"] = exc.fatal
        except Exception as exc:
            out["errors"].append(f"Message draft failed unexpectedly: {exc}")
            out["message"] = llm.template_request(row["claim_id"], row["policy_type"], row["missing_documents"])
    return out


def set_message(rid: str, msg: dict) -> None:
    st.session_state["msgs"][rid] = dict(msg)
    st.session_state.pop(f"w_subj_{rid}", None)  # force the editor to reload from the new draft
    st.session_state.pop(f"w_body_{rid}", None)


def store_result(rid: str, out: dict) -> None:
    st.session_state["ai"][rid] = out
    if out.get("message"):
        set_message(rid, out["message"])


def use_template(rid: str, row: dict) -> None:
    set_message(rid, llm.template_request(row["claim_id"], row["policy_type"], row["missing_documents"]))


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Claim ID": df["claim_id"],
        "Policy": df["policy_type"],
        "Amount (INR)": df["claim_amount"],
        "Incident": df["incident_date"],
        "Filed": df["filed_date"],
        "Status": df["status"].map(ICON),
        "Missing documents": df["missing_documents"].map("; ".join),
        "# Missing": df["missing_count"],
        "Flags for human review": df["flags"].map("; ".join),
    })


# --------------------------------------------------------------------------- #
# Sidebar: data source, settings, AI status
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("📋 Claims checker")
    uploaded = st.file_uploader("Upload claims CSV", type=["csv"], help="Columns: " + ", ".join(checker.REQUIRED_COLUMNS))
    if st.button("Use sample data (100 synthetic claims)", width="stretch"):
        st.session_state["use_sample"] = True
    st.caption("An uploaded file takes priority over the sample data.")
    with st.expander("Settings"):
        late_days = st.number_input("Flag claims filed more than N days after the incident", 1, 3650, checker.DEFAULT_LATE_DAYS)
        model = st.text_input("Groq model", get_secret("GROQ_MODEL", llm.DEFAULT_MODEL))
        version = st.selectbox("Prompt version", ["v2", "v1"], help="v1 = baseline prompt, v2 = improved prompt (see README).")
    api_key = get_secret("GROQ_API_KEY")
    if api_key:
        st.success("Groq API key found", icon="🔑")
    else:
        st.warning("No GROQ_API_KEY set. Completeness checks work; AI features are disabled.", icon="🔒")

client = None
if api_key:
    try:
        client = get_client(api_key)
    except Exception as exc:
        st.sidebar.error(f"Could not start the Groq client: {exc}")

# --------------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------------- #
data, source = None, ""
if uploaded is not None:
    data, source = uploaded.getvalue(), uploaded.name
elif st.session_state.get("use_sample"):
    try:
        data, source = SAMPLE_PATH.read_bytes(), "sample data"
    except FileNotFoundError:
        st.error("Sample file data/claims.csv was not found. Upload your own CSV instead.")
        st.stop()

st.title("Insurance Claim Completeness Checker")
st.info(
    "This tool only reports whether required documents are present and flags items for a person to review. "
    "It never approves or rejects a claim.", icon="🧑‍⚖️",
)

if data is None:
    st.subheader("Get started")
    st.markdown("Upload a CSV in the sidebar, or click **Use sample data** to try the app. Required columns:")
    st.dataframe(pd.DataFrame({
        "Column": checker.REQUIRED_COLUMNS,
        "Description": ["Unique ID", "Motor / Health / Home", "Amount claimed (INR)", "Date of incident",
                        "Date claim filed", "Semicolon-separated documents submitted", "Claimant's description"],
    }), hide_index=True, width="stretch")
    st.stop()

# Reset AI results when a different file is loaded
key = hashlib.md5(data).hexdigest()
if st.session_state.get("data_key") != key:
    for k in [k for k in st.session_state if str(k).startswith(("w_subj_", "w_body_"))]:
        del st.session_state[k]
    st.session_state["ai"] = {}
    st.session_state["msgs"] = {}
    st.session_state["data_key"] = key

try:
    raw, result = run_checks(data, int(late_days), date.today().isoformat())
except checker.ClaimsFileError as exc:
    st.error(f"**Cannot use this file.** {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Something went wrong while reading the file: {exc}")
    st.stop()

# --------------------------------------------------------------------------- #
# Headline numbers (pandas) and filters
# --------------------------------------------------------------------------- #
stats = checker.summarise(result)
cols = st.columns(5)
cols[0].metric("Claims", stats["total"])
cols[1].metric("✅ Complete", stats["complete"])
cols[2].metric("📄 Incomplete", stats["incomplete"])
cols[3].metric("⚠️ Needs attention", stats["attention"])
cols[4].metric("Value of open claims", money(stats["open_value"]))
st.caption(f"Source: {source}. Average documents missing per incomplete claim: {stats['avg_missing']:.1f}.")

f1, f2, f3 = st.columns([2, 2, 1.5])
status_sel = f1.multiselect("Status", checker.STATUSES, default=checker.STATUSES)
policy_sel = f2.multiselect("Policy type", sorted(result["policy_type"].unique()), default=sorted(result["policy_type"].unique()))
search = f3.text_input("Search claim ID")
mask = result["status"].isin(status_sel) & result["policy_type"].isin(policy_sel)
if search.strip():
    mask &= result["claim_id"].str.contains(search.strip(), case=False, regex=False)
view = result[mask]

tab_claims, tab_review, tab_export, tab_rules = st.tabs(["📋 Claims", "🔎 Review & message", "⬇️ Export", "ℹ️ Rules"])

# ------------------------------- Claims tab -------------------------------- #
with tab_claims:
    with st.expander("Uploaded data preview (first 20 rows)"):
        st.dataframe(raw.head(20), hide_index=True, width="stretch")
    if view.empty:
        st.info("No claims match the current filters.")
    else:
        st.dataframe(
            display_frame(view), hide_index=True, width="stretch",
            column_config={
                "Amount (INR)": st.column_config.NumberColumn(format="₹%d"),
                "Incident": st.column_config.DateColumn(format="DD MMM YYYY"),
                "Filed": st.column_config.DateColumn(format="DD MMM YYYY"),
                "Missing documents": st.column_config.TextColumn(width="large"),
                "Flags for human review": st.column_config.TextColumn(width="large"),
            },
        )
        st.caption(f"Showing {len(view)} of {len(result)} claims.")

# ------------------------------- Review tab -------------------------------- #
with tab_review:
    open_view = view[view["status"] != "Complete"]
    with st.container(border=True):
        st.markdown("**Batch: AI review and message drafts for all open claims in the current view**")
        b1, b2 = st.columns([1, 3])
        limit = b1.number_input("Max claims", 1, 500, min(25, max(1, len(open_view))), help="Keeps Groq usage predictable.")
        run_batch = b2.button(
            f"✨ Run AI for {min(len(open_view), int(limit))} open claim(s)",
            disabled=client is None or open_view.empty, type="primary",
        )
        if client is None:
            st.caption("Add GROQ_API_KEY to enable AI. You can still export template messages from the Export tab.")

    if run_batch:
        targets = open_view.head(int(limit))
        progress = st.progress(0.0, text="Starting…")
        done, problems = 0, 0
        with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(generate_for_claim, client, model, version, row): str(rid)
                       for rid, row in targets.to_dict("index").items()}
            for fut in cf.as_completed(futures):
                out = fut.result()
                store_result(futures[fut], out)
                done += 1
                problems += bool(out["errors"])
                progress.progress(done / len(futures), text=f"Reviewed {done} of {len(futures)}")
                if out["fatal"]:
                    for other in futures:
                        other.cancel()
                    st.error("Stopped early: " + out["errors"][0])
                    break
        progress.empty()
        st.success(f"AI review finished for {done} claim(s); {problems} had issues (shown per claim).")

    st.divider()
    if view.empty:
        st.info("No claims match the current filters.")
    else:
        ordered = view.assign(_p=view["status"].map(PRIORITY)).sort_values(["_p", "claim_id"])
        labels = {rid: f"{r.claim_id} · {r.policy_type} · {r.status}" for rid, r in ordered.iterrows()}
        rid = st.selectbox("Select a claim", list(labels), format_func=labels.get)
        row = result.loc[rid].to_dict()
        sid = str(rid)

        m = st.columns(4)
        m[0].metric("Status", ICON[row["status"]])
        m[1].metric("Amount", money(row["claim_amount"]))
        m[2].metric("Incident date", day(row["incident_date"]))
        m[3].metric("Filed date", day(row["filed_date"]))

        left, right = st.columns(2)
        with left:
            st.markdown("**Missing documents** (from the rules table)")
            if row["missing_documents"]:
                st.markdown("\n".join(f"- {d}" for d in row["missing_documents"]))
            else:
                st.success("All required documents are present. This is not an approval; a person decides next steps.")
            if row["unrecognised_documents"]:
                st.caption("Not matched to any rule: " + "; ".join(row["unrecognised_documents"]))
        with right:
            st.markdown("**Flags for human review** (rule-based)")
            if row["flags"]:
                for f in row["flags"]:
                    st.warning(f, icon="⚠️")
            else:
                st.caption("No data or date issues found.")

        with st.expander("Claimant description (as uploaded)"):
            st.write(row["description"])

        if st.button("✨ Generate AI review", disabled=client is None, key=f"gen_{sid}"):
            with st.spinner("Asking Groq…"):
                store_result(sid, generate_for_claim(client, model, version, row))
        ai = st.session_state["ai"].get(sid)

        if ai:
            for err in ai.get("errors", []):
                st.error(err)
            if ai.get("summary"):
                st.markdown("**AI summary**")
                st.markdown("\n\n".join(ai["summary"]))
            if ai.get("questions"):
                st.markdown("**Questions for the human reviewer** (description vs dates)")
                for q in ai["questions"]:
                    st.warning(q, icon="❓")
            elif ai.get("summary"):
                st.caption("The AI found no mismatch between the description and the dates.")

        if row["missing_documents"]:
            st.markdown("**Request message** (editable before you send it)")
            draft = st.session_state["msgs"].get(sid)
            if draft is None:
                st.button("Use standard template (no AI)", key=f"tpl_{sid}", on_click=use_template, args=(sid, row))
            else:
                st.caption(f"Source: {draft['source']}. Review before sending.")
                st.session_state.setdefault(f"w_subj_{sid}", draft["subject"])
                st.session_state.setdefault(f"w_body_{sid}", draft["body"])
                draft["subject"] = st.text_input("Subject", key=f"w_subj_{sid}")
                draft["body"] = st.text_area("Message", key=f"w_body_{sid}", height=280)
                st.download_button(
                    "Download this message (.txt)",
                    f"Subject: {draft['subject']}\n\n{draft['body']}\n".encode("utf-8"),
                    file_name=f"request_{row['claim_id']}.txt",
                )

# ------------------------------- Export tab -------------------------------- #
with tab_export:
    st.markdown("**Claims table** (all claims, with status and missing documents)")
    st.download_button("Download claims report (CSV)", checker.to_export(result).to_csv(index=False).encode("utf-8"),
                       file_name="claims_completeness_report.csv", mime="text/csv")

    st.markdown("**Request messages**")
    need_msg = result[result["missing_count"] > 0]
    fill_templates = st.checkbox("Use the standard template for claims without a draft yet", value=True)
    msgs = []
    for rid, r in need_msg.iterrows():
        sid = str(rid)
        if sid in st.session_state["msgs"]:
            d = st.session_state["msgs"][sid]
            msgs.append({"claim_id": r["claim_id"], "subject": d["subject"], "message": d["body"], "source": d["source"]})
        elif fill_templates:
            t = llm.template_request(r["claim_id"], r["policy_type"], r["missing_documents"])
            msgs.append({"claim_id": r["claim_id"], "subject": t["subject"], "message": t["body"], "source": "Template"})
    if msgs:
        mdf = pd.DataFrame(msgs)
        st.caption(f"{len(mdf)} message(s) ready. Drafts you edited in the Review tab are used as edited.")
        st.dataframe(mdf, hide_index=True, width="stretch")
        text = "\n\n" + ("\n" + "=" * 60 + "\n\n").join(
            f"To: claimant of {m['claim_id']}\nSubject: {m['subject']}\n\n{m['message']}" for m in msgs)
        e1, e2 = st.columns(2)
        e1.download_button("Download messages (CSV)", mdf.to_csv(index=False).encode("utf-8"), file_name="request_messages.csv", mime="text/csv")
        e2.download_button("Download messages (TXT)", text.strip().encode("utf-8"), file_name="request_messages.txt")
    else:
        st.info("No messages to export yet. Tick the template option or generate drafts in the Review tab.")

# --------------------------------- Rules tab ------------------------------- #
with tab_rules:
    st.markdown("**Required documents per policy type** (rules table in `checker.py`)")
    rules = pd.DataFrame({p: pd.Series(d) for p, d in checker.REQUIRED_DOCUMENTS.items()}).fillna("")
    st.dataframe(rules, hide_index=True, width="stretch")
    st.markdown(
        f"- Claims of **₹{checker.HIGH_VALUE_THRESHOLD:,}** or more also need: {', '.join(checker.HIGH_VALUE_EXTRA_DOCS)}.\n"
        f"- Claims filed more than **{int(late_days)} days** after the incident are flagged for review.\n"
        "- **Needs Attention** = a data issue a person should check (date order, future dates, missing amount, "
        "unknown policy type, duplicate ID, very short description).\n"
        "- Document spellings such as *DL*, *Driving License* or *licence* are treated as the same document."
    )
