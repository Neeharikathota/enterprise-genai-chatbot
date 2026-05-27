"""
app.py
======
Main Streamlit application — Enterprise RAG Multi-Agent Chatbot.

HOW TO RUN:
    streamlit run app.py

SECTIONS:
1. Sidebar        — config, stats, RBAC role selector
2. Chat Tab        — main chatbot interface
3. Dashboard Tab   — usage metrics and observability
4. Logs Tab        — raw agent decision logs
5. IDP Tab         — Intelligent Document Processing (file upload)
"""

import os
import re
import json
import time
import logging
import pandas as pd
import streamlit as st
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG — must be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise GenAI Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# SUPPRESS noisy logs in Streamlit
# ─────────────────────────────────────────────
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("faiss").setLevel(logging.WARNING)

# ─────────────────────────────────────────────
# LAZY IMPORTS — only load heavy libs once
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Loading RAG pipeline & embedding model...")
def load_pipeline():
    """
    Cache the RAG pipeline and agent orchestrator across reruns.
    WHY cache_resource: SentenceTransformer model is ~90MB. Loading it
    on every Streamlit rerun would make the app unusable.
    """
    from data_generator import generate_dataset
    from rag_pipeline import RAGPipeline
    from agents import AgentOrchestrator

    # Generate dataset if not present
    if not os.path.exists("data/enterprise_knowledge_base.csv"):
        generate_dataset(n=2000)

    # Build RAG index
    pipeline = RAGPipeline()
    pipeline.build_index()

    # Create orchestrator
    orchestrator = AgentOrchestrator(pipeline)

    return pipeline, orchestrator

# ─────────────────────────────────────────────
# CUSTOM CSS — enterprise dark theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background - clean white */
    .stApp { background-color: #ffffff; color: #1a1a1a; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #f5f7fa; border-right: 1px solid #e0e0e0; }

    /* Chat messages */
    .user-msg {
        background: #e8f4fd; border-left: 4px solid #2196F3;
        padding: 12px 16px; border-radius: 8px; margin: 8px 0;
        color: #1a1a1a;
    }
    .assistant-msg {
        background: #e8f5e9; border-left: 4px solid #4CAF50;
        padding: 12px 16px; border-radius: 8px; margin: 8px 0;
        color: #1a1a1a;
    }
    .warning-box {
        background: #fff8e1; border-left: 4px solid #FF9800;
        padding: 10px 14px; border-radius: 6px; margin: 6px 0;
        font-size: 0.85em; color: #e65100;
    }
    .source-card {
        background: #f5f5f5; border: 1px solid #e0e0e0;
        padding: 8px 12px; border-radius: 6px; margin: 4px 0;
        font-size: 0.82em; color: #1a1a1a;
    }
    .confidence-high   { color: #2e7d32; font-weight: bold; }
    .confidence-medium { color: #f57f17; font-weight: bold; }
    .confidence-low    { color: #c62828; font-weight: bold; }
    .agent-badge {
        display: inline-block; padding: 2px 8px; border-radius: 12px;
        font-size: 0.75em; font-weight: 600; margin: 2px;
    }
    .badge-router    { background: #1565C0; color: white; }
    .badge-retriever { background: #1B5E20; color: white; }
    .badge-reasoning { background: #4A148C; color: white; }
    .badge-validator { background: #BF360C; color: white; }
    hr.divider { border: none; border-top: 1px solid #e0e0e0; margin: 16px 0; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
def render_sidebar(pipeline, orchestrator):
    """Sidebar: pipeline stats, role selector, API key input."""
    with st.sidebar:
        st.markdown("## 🏦 Enterprise GenAI")
        st.markdown("**RAG + Multi-Agent System**")
        st.markdown("---")

        # ── API Key ───────────────────────────────────────────
        st.markdown("### 🔑 LLM Configuration")
        api_key = st.text_input(
            "Anthropic API Key (optional)",
            type="password",
            placeholder="sk-ant-...",
            help="Leave blank for simulated responses (demo mode)"
        )
        if api_key:
            os.environ["ANTHROPIC_API_KEY"] = api_key
            # Refresh client
            orchestrator.anthropic_client = __import__('anthropic').Anthropic(api_key=api_key)
            orchestrator.reasoning_agent.client = orchestrator.anthropic_client
            st.success("✅ API key set — live mode active")
        else:
            st.info("ℹ️ Demo mode (simulated LLM)")

        st.markdown("---")

        # ── RBAC Role ─────────────────────────────────────────
        st.markdown("### 👤 User Role (RBAC)")
        role = st.selectbox(
            "Select Role",
            ["analyst", "admin", "viewer"],
            help="Controls what data and query complexity is permitted"
        )
        st.session_state["user_role"] = role

        role_perms = {
            "admin":   "🔴 Full access — all domains, no restrictions",
            "analyst": "🟡 Standard access — all domains, standard queries",
            "viewer":  "🟢 Read-only — simplified queries, no sensitive data"
        }
        st.caption(role_perms.get(role, ""))

        st.markdown("---")

        # ── Pipeline Stats ────────────────────────────────────
        st.markdown("### 📊 Pipeline Stats")
        stats = pipeline.get_stats()
        st.metric("Vectors Indexed", f"{stats['total_vectors']:,}")
        st.metric("Embedding Model", stats["embedding_model"])
        st.metric("Vector Dimension", stats["embedding_dimension"])
        st.metric("Chunk Size", f"{stats['chunk_size']} chars")
        st.metric("Top-K Retrieval", stats["top_k"])
        st.caption(f"Index loaded: {'✅ Yes' if stats['is_indexed'] else '❌ No'}")

        st.markdown("---")

        # ── Session Info ──────────────────────────────────────
        total_q = len(orchestrator.metrics_log)
        st.markdown("### 📈 Session")
        st.metric("Queries This Session", total_q)
        if total_q > 0:
            avg_conf = sum(m["confidence"] for m in orchestrator.metrics_log) / total_q
            conf_color = "confidence-high" if avg_conf > 0.6 else (
                "confidence-medium" if avg_conf > 0.35 else "confidence-low")
            st.markdown(f"Avg Confidence: <span class='{conf_color}'>{avg_conf:.2f}</span>",
                        unsafe_allow_html=True)

        st.markdown("---")
        st.caption("NTT DATA | GenAI Workshop 2025")
        st.caption("Tech: FAISS · SentenceTransformers · Claude · Streamlit")


# ═══════════════════════════════════════════════════════════════
# TAB 1: CHAT
# ═══════════════════════════════════════════════════════════════
def render_chat_tab(orchestrator):
    """Main chat interface."""
    st.markdown("## 💬 Enterprise Knowledge Assistant")
    st.markdown(
        "Ask me anything about **BFSI**, **Healthcare**, or **Government** policies, SOPs, and compliance frameworks."
    )

    # ── Initialise chat history ───────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_response" not in st.session_state:
        st.session_state.last_response = None

    # ── Example queries ───────────────────────────────────────
    st.markdown("**Try these example queries:**")
    col1, col2, col3 = st.columns(3)
    examples = [
        ("🏦 BFSI", "What are the AML transaction monitoring thresholds?"),
        ("🏥 Healthcare", "What are the HIPAA data encryption requirements?"),
        ("🏛️ Government", "What is the procurement threshold for open tender?")
    ]
    for col, (label, q) in zip([col1, col2, col3], examples):
        with col:
            if st.button(f"{label}", use_container_width=True, help=q):
                st.session_state["prefill_query"] = q

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Display chat history ──────────────────────────────────
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="user-msg">👤 <strong>You:</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="assistant-msg">🤖 <strong>Assistant:</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True
                )
                # Show sources if stored
                if msg.get("sources"):
                    with st.expander("📚 Sources used", expanded=False):
                        for s in msg["sources"]:
                            score_pct = int(s["score"] * 100)
                            st.markdown(
                                f'<div class="source-card">📄 <strong>{s["title"]}</strong>'
                                f' | {s["domain"]} | Risk: {s["risk_level"]}'
                                f' | Match: {score_pct}%</div>',
                                unsafe_allow_html=True
                            )
                if msg.get("warnings"):
                    for w in msg["warnings"]:
                        st.markdown(f'<div class="warning-box">⚠️ {w}</div>', unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Input form ────────────────────────────────────────────
    prefill = st.session_state.pop("prefill_query", "")
    with st.form("chat_form", clear_on_submit=True):
        query = st.text_input(
            "Your question:",
            value=prefill,
            placeholder="e.g. What are the KYC requirements for high-risk customers?",
            label_visibility="collapsed"
        )
        col_send, col_clear = st.columns([4, 1])
        with col_send:
            submitted = st.form_submit_button("📨 Send", use_container_width=True)
        with col_clear:
            clear = st.form_submit_button("🗑️ Clear", use_container_width=True)

    if clear:
        st.session_state.messages = []
        st.session_state.last_response = None
        st.rerun()

    if submitted and query.strip():
        # Add user message
        st.session_state.messages.append({"role": "user", "content": query})

        # Run pipeline with spinner
        with st.spinner("🔍 Agents working... Retrieving → Reasoning → Validating"):
            role = st.session_state.get("user_role", "analyst")
            response = orchestrator.run(query=query, user_role=role)

        st.session_state.last_response = response

        # Add assistant message with metadata
        st.session_state.messages.append({
            "role": "assistant",
            "content": response["answer"],
            "sources": response.get("sources", []),
            "warnings": response.get("warnings", [])
        })
        st.rerun()

    # ── Response detail panel ─────────────────────────────────
    if st.session_state.last_response:
        resp = st.session_state.last_response
        render_response_metadata(resp)


def render_response_metadata(resp):
    """Show confidence, metrics, and agent trace for the last response."""
    st.markdown("### 📊 Last Response Analytics")

    conf = resp.get("confidence_score", 0)
    if conf >= 0.6:
        conf_class = "confidence-high"
        conf_label = "HIGH"
    elif conf >= 0.35:
        conf_class = "confidence-medium"
        conf_label = "MEDIUM"
    else:
        conf_class = "confidence-low"
        conf_label = "LOW"

    m = resp.get("metrics", {})
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Confidence", f"{conf:.2f}", help="Composite score from retrieval + validation")
    col2.metric("Total Latency", f"{m.get('total_pipeline_ms', 0):.0f}ms")
    col3.metric("Retrieval", f"{m.get('retrieval_ms', 0):.0f}ms")
    col4.metric("LLM", f"{m.get('llm_ms', 0):.0f}ms")
    col5.metric("Chunks Used", m.get("num_chunks_retrieved", 0))

    # Agent trace
    with st.expander("🔬 Agent Decision Trace", expanded=False):
        for log in resp.get("agent_logs", []):
            agent = log.get("agent", "Unknown")
            badge_class = {
                "RoutingAgent": "badge-router",
                "RetrieverAgent": "badge-retriever",
                "ReasoningAgent": "badge-reasoning",
                "ValidationAgent": "badge-validator"
            }.get(agent, "")
            st.markdown(
                f'<span class="agent-badge {badge_class}">{agent}</span> '
                f'<code>{log.get("decision", "—")}</code><br>'
                f'<small>⏰ {log.get("timestamp", "")}</small>',
                unsafe_allow_html=True
            )
            st.markdown("")


# ═══════════════════════════════════════════════════════════════
# TAB 2: DASHBOARD
# ═══════════════════════════════════════════════════════════════
def render_dashboard_tab(orchestrator):
    """Usage metrics and observability dashboard."""
    st.markdown("## 📈 Observability Dashboard")

    summary = orchestrator.get_metrics_summary()
    logs = orchestrator.metrics_log

    if not logs:
        st.info("No queries yet. Ask something in the Chat tab first.")
        return

    # ── Top metrics ───────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Queries", summary.get("total_queries", 0))
    col2.metric("Avg Confidence", f"{summary.get('avg_confidence', 0):.2f}")
    col3.metric("Avg Latency", f"{summary.get('avg_latency_ms', 0):.0f} ms")
    col4.metric("Error Rate", f"{summary.get('error_rate', 0)*100:.1f}%")

    st.markdown("---")

    # ── Confidence over time ──────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 📉 Confidence Over Queries")
        df_log = pd.DataFrame(logs)
        if "confidence" in df_log.columns:
            st.line_chart(df_log["confidence"], color="#4CAF50")

    with col_b:
        st.markdown("#### ⏱️ Latency Over Queries (ms)")
        if "total_ms" in df_log.columns:
            st.line_chart(df_log["total_ms"], color="#2196F3")

    # ── Domain distribution ───────────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("#### 🌐 Domain Distribution")
        domain_dist = summary.get("domain_distribution", {})
        if domain_dist:
            df_domain = pd.DataFrame(
                list(domain_dist.items()), columns=["Domain", "Count"]
            ).set_index("Domain")
            st.bar_chart(df_domain)

    with col_d:
        st.markdown("#### 📊 Query Types")
        if "query_type" in df_log.columns:
            type_counts = df_log["query_type"].value_counts().reset_index()
            type_counts.columns = ["Query Type", "Count"]
            st.bar_chart(type_counts.set_index("Query Type"))

    # ── Raw metrics table ─────────────────────────────────────
    st.markdown("#### 📋 Raw Query Log")
    st.dataframe(
        df_log[["timestamp", "query_type", "domain", "confidence", "total_ms", "warnings"]],
        use_container_width=True,
        height=300
    )

    # ── Retrieval accuracy proxy ──────────────────────────────
    st.markdown("#### 🎯 Retrieval Accuracy Proxy")
    if "confidence" in df_log.columns:
        high_conf = (df_log["confidence"] >= 0.6).sum()
        med_conf = ((df_log["confidence"] >= 0.35) & (df_log["confidence"] < 0.6)).sum()
        low_conf = (df_log["confidence"] < 0.35).sum()
        total = len(df_log)
        col_x, col_y, col_z = st.columns(3)
        col_x.metric("High Confidence (≥0.6)", f"{high_conf} ({high_conf/total*100:.0f}%)")
        col_y.metric("Medium (0.35–0.6)", f"{med_conf} ({med_conf/total*100:.0f}%)")
        col_z.metric("Low (<0.35)", f"{low_conf} ({low_conf/total*100:.0f}%)")


# ═══════════════════════════════════════════════════════════════
# TAB 3: LOGS
# ═══════════════════════════════════════════════════════════════
def render_logs_tab():
    """Display raw log files for debugging."""
    st.markdown("## 🔍 System Logs (LLMOps / Observability)")

    log_file = "logs/rag_pipeline.log"
    metrics_file = "logs/metrics.jsonl"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📄 RAG Pipeline Log")
        if os.path.exists(log_file):
            with open(log_file, "r") as f:
                lines = f.readlines()
            recent = lines[-50:] if len(lines) > 50 else lines
            st.text_area("Last 50 lines", value="".join(recent), height=400)
        else:
            st.info("No log file yet. Build the index first.")

    with col2:
        st.markdown("#### 📊 Metrics (JSONL)")
        if os.path.exists(metrics_file):
            with open(metrics_file, "r") as f:
                records = [json.loads(line) for line in f if line.strip()]
            if records:
                st.dataframe(pd.DataFrame(records), height=400, use_container_width=True)
        else:
            st.info("No metrics yet. Ask a question first.")

    # ── RCA Section ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 🔧 Root Cause Analysis (RCA) Guide")
    rca_items = [
        ("Low confidence scores", "Retrieval quality poor → check chunk size, embedding model, top-k setting"),
        ("High latency", "FAISS search slow → try IndexIVFFlat for larger datasets; LLM slow → check API quota"),
        ("Hallucinated answers", "LLM ignored context → strengthen system prompt; check retrieved chunks for relevance"),
        ("Missing sources", "Domain filter too strict → check domain detection in RoutingAgent"),
        ("Prompt injection blocked", "RoutingAgent correctly blocked → review injection patterns if false positive"),
        ("Empty responses", "LLM API error or token limit → check logs/rag_pipeline.log for API errors"),
    ]
    for problem, solution in rca_items:
        with st.expander(f"❗ {problem}"):
            st.markdown(f"**Root Cause & Fix:** {solution}")


# ═══════════════════════════════════════════════════════════════
# TAB 4: INTELLIGENT DOCUMENT PROCESSING
# ═══════════════════════════════════════════════════════════════
def render_idp_tab():
    """
    IDP: Intelligent Document Processing
    =====================================
    WHY IDP?
    In enterprise settings, documents arrive as unstructured text (PDFs, emails, forms).
    We need to:
    1. CLASSIFY the document type (policy, SOP, contract, form)
    2. EXTRACT structured fields (dates, amounts, entities)
    3. VALIDATE extraction confidence (flag low-confidence fields for human review)

    This tab simulates that pipeline.
    """
    st.markdown("## 📄 Intelligent Document Processing (IDP)")
    st.markdown(
        "Upload a text document to classify it, extract key entities, "
        "and validate data quality — simulating an enterprise IDP pipeline."
    )

    uploaded_file = st.file_uploader(
        "Upload a .txt document",
        type=["txt"],
        help="Upload any enterprise document for automatic classification and extraction"
    )

    # ── Sample text for demo ──────────────────────────────────
    st.markdown("**Or use this sample document:**")
    sample_text = """
POLICY: AML Transaction Monitoring Procedure
Effective Date: 2024-01-15
Owner: Risk & Compliance Team
Risk Level: High
Region: APAC

This policy mandates that all transactions above $10,000 must be flagged for 
AML review within 24 hours. Suspicious Activity Reports (SARs) must be filed 
within 30 days. Customer due diligence must be refreshed annually for high-risk 
accounts. The compliance officer must sign off on all escalations.

Contact: compliance@enterprise.com | Hotline: 1-800-555-0199
Reference: FATF Recommendation 16, Basel III Section 4.2
"""
    use_sample = st.button("📋 Use Sample Document")
    if use_sample:
        st.session_state["idp_text"] = sample_text

    text_to_process = None
    if uploaded_file:
        text_to_process = uploaded_file.read().decode("utf-8", errors="ignore")
        st.session_state["idp_text"] = text_to_process
    elif "idp_text" in st.session_state:
        text_to_process = st.session_state["idp_text"]

    if text_to_process:
        st.markdown("#### 📝 Document Preview")
        st.text_area("Content", text_to_process, height=200)

        if st.button("🔬 Run IDP Pipeline", type="primary"):
            with st.spinner("Classifying, extracting, validating..."):
                idp_result = run_idp_pipeline(text_to_process)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🏷️ Classification")
                st.success(f"**Document Type:** {idp_result['doc_type']}")
                st.metric("Classification Confidence", f"{idp_result['class_confidence']:.0%}")
                st.markdown("**Detected Domain:**", )
                st.info(idp_result["domain"])

            with col2:
                st.markdown("#### 🔍 Extracted Entities")
                for field, value in idp_result["extracted"].items():
                    conf = idp_result["field_confidence"].get(field, 1.0)
                    if conf < 0.7:
                        st.markdown(
                            f'<div class="warning-box">⚠️ <strong>{field}</strong>: {value} '
                            f'(Low confidence: {conf:.0%})</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(f"✅ **{field}**: {value}")

            st.markdown("#### 📊 Validation Report")
            for issue in idp_result["validation_issues"]:
                st.warning(issue)
            if not idp_result["validation_issues"]:
                st.success("All fields validated successfully.")


def run_idp_pipeline(text: str) -> dict:
    """
    Simulate IDP pipeline:
    1. Classify document type
    2. Extract key entities with regex
    3. Validate extraction confidence
    """
    text_lower = text.lower()

    # ── Classification ────────────────────────────────────────
    type_scores = {
        "Policy Document": sum(1 for w in ["policy", "procedure", "mandate", "guidelines", "framework"] if w in text_lower),
        "SOP": sum(1 for w in ["sop", "step", "workflow", "process", "instructions"] if w in text_lower),
        "Compliance Report": sum(1 for w in ["report", "audit", "finding", "non-compliance", "breach"] if w in text_lower),
        "Contract": sum(1 for w in ["agreement", "party", "clause", "hereby", "terms and conditions"] if w in text_lower),
    }
    doc_type = max(type_scores, key=type_scores.get)
    max_score = type_scores[doc_type]
    class_confidence = min(0.55 + max_score * 0.1, 0.98)

    # Domain classification
    domain_scores = {
        "BFSI": sum(1 for w in ["aml", "transaction", "kyc", "bank", "payment", "fatf", "basel"] if w in text_lower),
        "Healthcare": sum(1 for w in ["patient", "clinical", "hipaa", "drug", "medical"] if w in text_lower),
        "Government": sum(1 for w in ["procurement", "citizen", "tax", "public", "tender"] if w in text_lower),
    }
    domain = max(domain_scores, key=domain_scores.get)

    # ── Entity Extraction ─────────────────────────────────────
    extracted = {}
    field_confidence = {}

    # Date extraction
    date_match = re.search(r"\d{4}-\d{2}-\d{2}", text)
    if date_match:
        extracted["Effective Date"] = date_match.group()
        field_confidence["Effective Date"] = 0.95
    else:
        extracted["Effective Date"] = "Not found"
        field_confidence["Effective Date"] = 0.1

    # Owner extraction
    owner_match = re.search(r"owner[:\s]+(.+?)(?:\n|$)", text, re.IGNORECASE)
    if owner_match:
        extracted["Owner"] = owner_match.group(1).strip()
        field_confidence["Owner"] = 0.88
    else:
        extracted["Owner"] = "Not detected"
        field_confidence["Owner"] = 0.2

    # Risk level
    risk_match = re.search(r"risk\s+level[:\s]+(low|medium|high|critical)", text, re.IGNORECASE)
    if risk_match:
        extracted["Risk Level"] = risk_match.group(1).title()
        field_confidence["Risk Level"] = 0.92
    else:
        extracted["Risk Level"] = "Not specified"
        field_confidence["Risk Level"] = 0.15

    # Region
    region_match = re.search(r"region[:\s]+(\w+)", text, re.IGNORECASE)
    if region_match:
        extracted["Region"] = region_match.group(1)
        field_confidence["Region"] = 0.85
    else:
        extracted["Region"] = "Not specified"
        field_confidence["Region"] = 0.3

    # Monetary amounts
    money_matches = re.findall(r"\$[\d,]+", text)
    extracted["Monetary Amounts"] = ", ".join(money_matches) if money_matches else "None found"
    field_confidence["Monetary Amounts"] = 0.90 if money_matches else 0.5

    # Email / contact
    email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    if email_match:
        extracted["Contact Email"] = email_match.group()
        field_confidence["Contact Email"] = 0.99

    # References
    refs = re.findall(r"(?:FATF|Basel|HIPAA|PCI-DSS|ISO)\s+[\w\s.]+\d+", text)
    extracted["Regulatory References"] = "; ".join(refs) if refs else "None"
    field_confidence["Regulatory References"] = 0.80 if refs else 0.3

    # ── Validation ────────────────────────────────────────────
    validation_issues = []
    for field, conf in field_confidence.items():
        if conf < 0.5:
            validation_issues.append(f"Low confidence on '{field}' ({conf:.0%}) — manual review recommended")

    return {
        "doc_type": doc_type,
        "class_confidence": class_confidence,
        "domain": domain,
        "extracted": extracted,
        "field_confidence": field_confidence,
        "validation_issues": validation_issues
    }


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    # Load pipeline
    pipeline, orchestrator = load_pipeline()

    # Sidebar
    render_sidebar(pipeline, orchestrator)

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "💬 Chat", "📈 Dashboard", "🔍 Logs & RCA", "📄 Document Processing"
    ])

    with tab1:
        render_chat_tab(orchestrator)

    with tab2:
        render_dashboard_tab(orchestrator)

    with tab3:
        render_logs_tab()

    with tab4:
        render_idp_tab()


if __name__ == "__main__":
    main()
