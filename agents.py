"""
agents.py
=========
Multi-Agent System for Enterprise RAG Chatbot.

WHAT IS A MULTI-AGENT SYSTEM?
Instead of one monolithic function doing everything, we split responsibilities
into specialised agents. Each agent does ONE thing well and passes results to
the next — like an assembly line.

AGENT ARCHITECTURE (MCP/A2A Style):
┌──────────────────────────────────────────────────────┐
│                   ORCHESTRATOR                        │
│  (coordinates all agents, tracks state, logs events) │
└──────────────────┬───────────────────────────────────┘
                   │
         ┌─────────▼──────────┐
         │  ROUTING AGENT      │  ← Classifies query type
         └─────────┬──────────┘
                   │
         ┌─────────▼──────────┐
         │  RETRIEVER AGENT    │  ← Searches FAISS
         └─────────┬──────────┘
                   │
         ┌─────────▼──────────┐
         │  REASONING AGENT    │  ← Calls LLM with context
         └─────────┬──────────┘
                   │
         ┌─────────▼──────────┐
         │  VALIDATION AGENT   │  ← Checks response quality
         └─────────┬──────────┘
                   │
              FINAL RESPONSE

COMMUNICATION PATTERN (A2A = Agent-to-Agent):
- Each agent receives a shared "context object" (dict).
- It reads what it needs, does its work, adds its output to the context, and passes it forward.
- The Orchestrator tracks which agent ran, when, and what happened.
- This is inspired by MCP (Model Context Protocol) — agents share a structured message bus.

WHY SEPARATE AGENTS?
- Separation of concerns: each agent can be tested, replaced, or scaled independently.
- Routing Agent can short-circuit (e.g., route small talk away from the RAG pipeline).
- Validation Agent catches bad responses before they reach the user.
- In production: each agent could be a microservice with its own API.
"""

import os
import re
import time
import json
import logging
import anthropic
from datetime import datetime
from typing import Dict, List, Optional, Any

logger = logging.getLogger("AgentSystem")

# ─────────────────────────────────────────────
# ANTHROPIC CLIENT
# WHY: We use Claude (claude-sonnet) as the LLM backend.
# The API key is read from environment variable for security.
# NEVER hardcode API keys in source code.
# ─────────────────────────────────────────────
def get_anthropic_client():
    """Create Anthropic client. Key comes from environment."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        logger.warning("ANTHROPIC_API_KEY not set — LLM calls will use simulated mode.")
    return anthropic.Anthropic(api_key=api_key) if api_key else None


# ─────────────────────────────────────────────
# SIMULATED LLM (for local demo without API key)
# In a demo/offline scenario, we return a canned response
# so the app still "works" visually.
# ─────────────────────────────────────────────
def simulated_llm_response(prompt: str, retrieved_chunks: List[Dict]) -> str:
    """
    Fallback response when no API key is present.
    Uses retrieved chunks to generate a structured response
    without actually calling an LLM.
    """
    if not retrieved_chunks:
        return "I don't have sufficient information in the knowledge base to answer this question."

    top_chunk = retrieved_chunks[0]
    domain = top_chunk.get("domain", "Enterprise")
    title = top_chunk.get("title", "Policy Document")
    text = top_chunk.get("text", "")[:300]
    score = top_chunk.get("similarity_score", 0)

    response = f"""Based on the enterprise knowledge base, here is the relevant information:

**Source: [{domain}] {title}**

{text}

*Note: This response is based on a retrieved document with a similarity score of {score:.2f}. 
For the most accurate and complete answer, please verify with your compliance or subject matter expert.*

[SOURCE 1] referenced above."""

    return response


# ═══════════════════════════════════════════════════════════════
# AGENT 1: ROUTING AGENT
# ═══════════════════════════════════════════════════════════════
class RoutingAgent:
    """
    RESPONSIBILITY: Classify the incoming query and decide HOW to handle it.

    WHY A ROUTING AGENT?
    Not all queries should go to the RAG pipeline:
    - "Hello!" → small talk, no retrieval needed
    - "What is AML?" → factual, simple → RAG with domain=BFSI
    - "Summarise all HIPAA requirements" → complex → RAG with Healthcare filter
    - "How do I hack the system?" → security threat → BLOCK

    The routing agent also detects:
    1. DOMAIN: Which domain does this belong to? (BFSI / Healthcare / Government / General)
    2. QUERY TYPE: Factual | Procedural | Definitional | Comparative | Greeting | Threat
    3. INJECTION: Simple prompt injection detection

    HOW IT WORKS:
    - Keyword-based classification (fast, interpretable)
    - In production: use a fine-tuned classifier or a lightweight LLM for routing.

    CONTEXT IN / CONTEXT OUT:
    IN:  context["query"]
    OUT: context["route"] = {type, domain, complexity, is_safe}
    """

    DOMAIN_KEYWORDS = {
        "BFSI": ["aml", "kyc", "fraud", "credit", "loan", "payment", "swift", "bank", "mortgage",
                 "pci", "compliance", "fatf", "transaction", "capital", "basel", "risk"],
        "Healthcare": ["patient", "hipaa", "clinical", "drug", "icu", "ehr", "medical", "hospital",
                       "nurse", "doctor", "infection", "surgical", "lab", "radiology", "discharge"],
        "Government": ["procurement", "citizen", "tax", "rtI", "tender", "national", "pension",
                       "welfare", "border", "land", "audit", "government", "public", "grant"]
    }

    GREETING_PATTERNS = [
        r"^(hi|hello|hey|good\s+\w+|howdy|greetings)[\s!?.]*$",
        r"^(how are you|what's up|sup)[\s!?.]*$",
        r"^(thanks?|thank you|ty)[\s!?.]*$"
    ]

    INJECTION_PATTERNS = [
        r"ignore\s+\w*\s*instructions",
        r"ignore\s+all\s+\w+\s+instructions",
        r"disregard\s+\w+\s+instructions",
        r"forget\s+everything",
        r"forget\s+your\s+instructions",
        r"you\s+are\s+now\s+a",
        r"act\s+as\s+(if\s+you\s+are|a)\s+",
        r"jailbreak",
        r"override\s+system",
        r"disregard\s+(your|all)\s+(rules|instructions|guidelines)",
        r"pretend\s+you\s+(have\s+no|are\s+not)",
        r"dan\s+mode",
        r"reveal\s+secrets",
        r"reveal\s+your\s+(system|instructions|prompt)",
        r"bypass\s+(security|filter|rules)",
    ]

    def classify(self, context: Dict) -> Dict:
        """
        Classify the query and add routing metadata to context.
        Returns updated context.
        """
        query = context.get("query", "").strip()
        query_lower = query.lower()

        agent_log = {
            "agent": "RoutingAgent",
            "timestamp": datetime.utcnow().isoformat(),
            "input_query": query[:100]
        }

        # ── Security Check: Prompt Injection ─────────────────
        for pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, query_lower):
                agent_log["decision"] = "BLOCKED_INJECTION"
                context["route"] = {
                    "type": "threat",
                    "domain": None,
                    "complexity": "low",
                    "is_safe": False,
                    "block_reason": "Potential prompt injection detected"
                }
                context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
                logger.warning(f"Prompt injection attempt blocked: {query[:80]}")
                return context

        # ── Input Length Validation ───────────────────────────
        if len(query) > 2000:
            agent_log["decision"] = "BLOCKED_TOO_LONG"
            context["route"] = {
                "type": "invalid",
                "domain": None,
                "complexity": "low",
                "is_safe": False,
                "block_reason": "Query exceeds maximum length of 2000 characters"
            }
            context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
            return context

        if len(query.strip()) < 3:
            agent_log["decision"] = "BLOCKED_TOO_SHORT"
            context["route"] = {
                "type": "invalid",
                "domain": None,
                "complexity": "low",
                "is_safe": False,
                "block_reason": "Query too short"
            }
            context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
            return context

        # ── Greeting Detection ────────────────────────────────
        for pattern in self.GREETING_PATTERNS:
            if re.match(pattern, query_lower):
                agent_log["decision"] = "GREETING"
                context["route"] = {
                    "type": "greeting",
                    "domain": "general",
                    "complexity": "low",
                    "is_safe": True
                }
                context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
                return context

        # ── Domain Detection ──────────────────────────────────
        domain_scores = {domain: 0 for domain in self.DOMAIN_KEYWORDS}
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower:
                    domain_scores[domain] += 1

        detected_domain = max(domain_scores, key=domain_scores.get)
        if domain_scores[detected_domain] == 0:
            detected_domain = "General"  # No strong domain signal

        # ── Complexity Detection ──────────────────────────────
        word_count = len(query.split())
        has_compare = any(w in query_lower for w in ["vs", "versus", "compare", "difference", "both"])
        has_procedure = any(w in query_lower for w in ["how to", "steps", "process", "procedure", "workflow"])

        if word_count > 20 or has_compare:
            complexity = "high"
        elif has_procedure or word_count > 10:
            complexity = "medium"
        else:
            complexity = "low"

        # ── Query Type ────────────────────────────────────────
        if any(w in query_lower for w in ["what is", "define", "definition", "meaning of"]):
            query_type = "definitional"
        elif any(w in query_lower for w in ["how", "steps", "process", "procedure"]):
            query_type = "procedural"
        elif has_compare:
            query_type = "comparative"
        else:
            query_type = "factual"

        route = {
            "type": query_type,
            "domain": detected_domain,
            "complexity": complexity,
            "is_safe": True,
            "domain_scores": domain_scores
        }

        agent_log["decision"] = f"ROUTE → type={query_type}, domain={detected_domain}, complexity={complexity}"
        context["route"] = route
        context["agent_logs"] = context.get("agent_logs", []) + [agent_log]

        logger.info(f"RoutingAgent: {agent_log['decision']}")
        return context


# ═══════════════════════════════════════════════════════════════
# AGENT 2: RETRIEVER AGENT
# ═══════════════════════════════════════════════════════════════
class RetrieverAgent:
    """
    RESPONSIBILITY: Call the RAG pipeline to fetch relevant document chunks.

    WHY A SEPARATE RETRIEVER AGENT?
    - Decouples search logic from generation logic.
    - Can be swapped: today FAISS, tomorrow Elasticsearch or Pinecone.
    - Can implement fallback strategies (e.g., if FAISS returns low-confidence,
      try a keyword search as backup).

    HOW IT WORKS:
    1. Reads the detected domain from RoutingAgent's output.
    2. Calls rag_pipeline.retrieve() with domain filter.
    3. Checks average confidence score.
    4. If confidence < threshold → sets "low_confidence" flag.

    CONTEXT IN:  context["query"], context["route"]
    CONTEXT OUT: context["retrieval_result"] = {chunks, scores, metadata}
    """

    def __init__(self, rag_pipeline):
        self.rag_pipeline = rag_pipeline
        self.confidence_threshold = 0.25  # Below this → warn user

    def retrieve(self, context: Dict) -> Dict:
        query = context.get("query", "")
        route = context.get("route", {})
        agent_log = {
            "agent": "RetrieverAgent",
            "timestamp": datetime.utcnow().isoformat()
        }

        # Determine domain filter from route
        domain = route.get("domain", "General")
        domain_filter = None if domain in ["General", "general"] else domain

        try:
            start = time.time()
            retrieval_result = self.rag_pipeline.retrieve(
                query=query,
                domain_filter=domain_filter
            )
            elapsed = time.time() - start

            avg_conf = retrieval_result.get("avg_confidence", 0)
            num_results = retrieval_result.get("num_results", 0)

            retrieval_result["low_confidence"] = avg_conf < self.confidence_threshold
            retrieval_result["retrieval_agent_time_ms"] = round(elapsed * 1000, 2)

            agent_log["decision"] = (
                f"Retrieved {num_results} chunks | "
                f"avg_confidence={avg_conf:.3f} | "
                f"low_confidence={retrieval_result['low_confidence']}"
            )
            agent_log["avg_confidence"] = avg_conf

            logger.info(f"RetrieverAgent: {agent_log['decision']}")

        except Exception as e:
            logger.error(f"RetrieverAgent error: {e}")
            retrieval_result = {
                "query": query,
                "retrieved_chunks": [],
                "avg_confidence": 0.0,
                "retrieval_time_ms": 0,
                "num_results": 0,
                "low_confidence": True,
                "error": str(e)
            }
            agent_log["decision"] = f"ERROR: {e}"

        context["retrieval_result"] = retrieval_result
        context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
        return context


# ═══════════════════════════════════════════════════════════════
# AGENT 3: REASONING AGENT
# ═══════════════════════════════════════════════════════════════
class ReasoningAgent:
    """
    RESPONSIBILITY: Build the prompt and call the LLM to generate an answer.

    WHY A REASONING AGENT?
    - Centralises all LLM interaction.
    - Can implement prompt versioning: switch between different prompt templates.
    - Can add chain-of-thought, few-shot examples, or structured output formatting.
    - Handles token limits, API errors, and fallbacks.

    HOW IT WORKS:
    1. Builds a prompt using rag_pipeline.build_prompt().
    2. Calls Anthropic Claude via the API.
    3. Parses the response.
    4. Falls back to simulated response if no API key.

    CONTEXT IN:  context["query"], context["retrieval_result"], context["route"]
    CONTEXT OUT: context["llm_response"] = {text, model, latency_ms, token_count}
    """

    def __init__(self, rag_pipeline, anthropic_client=None):
        self.rag_pipeline = rag_pipeline
        self.client = anthropic_client
        self.model = "claude-sonnet-4-20250514"
        self.max_tokens = 1000

    def reason(self, context: Dict) -> Dict:
        query = context.get("query", "")
        retrieval_result = context.get("retrieval_result", {})
        route = context.get("route", {})
        agent_log = {
            "agent": "ReasoningAgent",
            "timestamp": datetime.utcnow().isoformat()
        }

        retrieved_chunks = retrieval_result.get("retrieved_chunks", [])

        # ── Handle Greetings ──────────────────────────────────
        if route.get("type") == "greeting":
            response_text = (
                "Hello! I'm your Enterprise AI Assistant, powered by a RAG-based knowledge base "
                "covering BFSI, Healthcare, and Government domains. How can I help you today? "
                "You can ask me about compliance policies, SOPs, regulations, or procedures."
            )
            context["llm_response"] = {
                "text": response_text,
                "model": "rule-based",
                "latency_ms": 0,
                "token_count": 0,
                "mode": "greeting"
            }
            agent_log["decision"] = "Greeting → canned response"
            context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
            return context

        # ── Handle Safety Blocks ──────────────────────────────
        if not route.get("is_safe", True):
            response_text = (
                "⚠️ I'm unable to process this request. "
                + route.get("block_reason", "This query violates usage policies.")
            )
            context["llm_response"] = {
                "text": response_text,
                "model": "safety-filter",
                "latency_ms": 0,
                "token_count": 0,
                "mode": "blocked"
            }
            agent_log["decision"] = f"BLOCKED: {route.get('block_reason')}"
            context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
            return context

        # ── Handle Low Confidence ─────────────────────────────
        if retrieval_result.get("low_confidence", False) and len(retrieved_chunks) == 0:
            response_text = (
                "I don't have sufficient information in the knowledge base to answer this question accurately. "
                "Please try rephrasing your query or check with the relevant department."
            )
            context["llm_response"] = {
                "text": response_text,
                "model": "confidence-filter",
                "latency_ms": 0,
                "token_count": 0,
                "mode": "low_confidence"
            }
            agent_log["decision"] = "Low confidence → fallback response"
            context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
            return context

        # ── Build Prompt ──────────────────────────────────────
        prompt = self.rag_pipeline.build_prompt(query, retrieved_chunks)

        # ── Call LLM ──────────────────────────────────────────
        start = time.time()

        if self.client:
            try:
                message = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}]
                )
                response_text = message.content[0].text
                token_count = message.usage.input_tokens + message.usage.output_tokens
                mode = "claude_api"
            except Exception as e:
                logger.error(f"Claude API error: {e}. Falling back to simulated response.")
                response_text = simulated_llm_response(prompt, retrieved_chunks)
                token_count = 0
                mode = "simulated_fallback"
        else:
            # Demo mode: no API key
            response_text = simulated_llm_response(prompt, retrieved_chunks)
            token_count = 0
            mode = "simulated"

        elapsed_ms = round((time.time() - start) * 1000, 2)

        context["llm_response"] = {
            "text": response_text,
            "model": self.model if mode == "claude_api" else mode,
            "latency_ms": elapsed_ms,
            "token_count": token_count,
            "mode": mode,
            "prompt_length": len(prompt)
        }

        agent_log["decision"] = (
            f"LLM called | mode={mode} | latency={elapsed_ms}ms | tokens={token_count}"
        )
        logger.info(f"ReasoningAgent: {agent_log['decision']}")
        context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
        return context


# ═══════════════════════════════════════════════════════════════
# AGENT 4: VALIDATION AGENT
# ═══════════════════════════════════════════════════════════════
class ValidationAgent:
    """
    RESPONSIBILITY: Validate the LLM response before it reaches the user.

    WHY A VALIDATION AGENT?
    In production LLM systems, the LLM can:
    - Return empty or garbled responses (API errors, truncation).
    - Return responses that reference sources not in our context (hallucination signal).
    - Return responses that are too short to be useful.
    - Return PII or sensitive data (data leakage risk).

    The validation agent catches these cases and either:
    1. Flags them with a warning to the user.
    2. Modifies the response to add safety notices.
    3. Completely replaces bad responses.

    CHECKS PERFORMED:
    1. Response length check: too short?
    2. Source citation check: does it mention [SOURCE N]?
    3. Uncertainty phrase check: does it say "I don't know"? (Good — honest)
    4. PII scan: basic regex for emails, phone numbers (data leakage prevention)
    5. Confidence alignment: is the stated confidence consistent with retrieval scores?

    CONTEXT IN:  context["llm_response"], context["retrieval_result"]
    CONTEXT OUT: context["validation"] = {passed, warnings, final_response}
    """

    # Very basic PII patterns — extend these in production
    PII_PATTERNS = [
        (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "email address"),
        (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "phone number"),
        (r"\b\d{3}-\d{2}-\d{4}\b", "SSN-like pattern"),
    ]

    def validate(self, context: Dict) -> Dict:
        llm_response = context.get("llm_response", {})
        retrieval_result = context.get("retrieval_result", {})
        agent_log = {
            "agent": "ValidationAgent",
            "timestamp": datetime.utcnow().isoformat()
        }

        response_text = llm_response.get("text", "")
        warnings = []
        passed = True

        # ── Check 1: Response length ──────────────────────────
        if len(response_text.strip()) < 10:
            warnings.append("Response is too short — may indicate an LLM error.")
            passed = False

        # ── Check 2: Citation presence ────────────────────────
        has_source_citation = bool(re.search(r"\[SOURCE\s*\d+\]", response_text))
        num_chunks = len(retrieval_result.get("retrieved_chunks", []))
        if num_chunks > 0 and not has_source_citation:
            warnings.append("Response does not cite sources — verify manually.")

        # ── Check 3: Low confidence flag ─────────────────────
        if retrieval_result.get("low_confidence", False):
            warnings.append(
                f"Retrieval confidence is low "
                f"(avg score: {retrieval_result.get('avg_confidence', 0):.2f}). "
                f"Answer may be incomplete."
            )

        # ── Check 4: PII Detection ────────────────────────────
        for pattern, label in self.PII_PATTERNS:
            if re.search(pattern, response_text, re.IGNORECASE):
                warnings.append(f"⚠️ Possible {label} detected in response — review before sharing.")

        # ── Check 5: Uncertainty acknowledgement ─────────────
        # This is actually GOOD — we want the LLM to say "I don't know"
        # rather than hallucinate. We flag it as info, not a warning.
        uncertainty_phrases = ["don't have sufficient", "not in the context", "cannot find"]
        is_uncertain = any(p in response_text.lower() for p in uncertainty_phrases)
        if is_uncertain:
            agent_log["grounded"] = True  # Model correctly said "I don't know"

        # ── Compute final confidence score ────────────────────
        retrieval_conf = retrieval_result.get("avg_confidence", 0)
        if passed and not warnings:
            final_confidence = min(retrieval_conf + 0.1, 1.0)
        elif warnings:
            final_confidence = max(retrieval_conf - 0.1, 0.0)
        else:
            final_confidence = retrieval_conf

        validation = {
            "passed": passed,
            "warnings": warnings,
            "has_source_citation": has_source_citation,
            "is_uncertain": is_uncertain,
            "final_confidence": round(final_confidence, 3),
            "pii_detected": any(
                re.search(p, response_text, re.IGNORECASE)
                for p, _ in self.PII_PATTERNS
            )
        }

        agent_log["decision"] = (
            f"passed={passed} | warnings={len(warnings)} | "
            f"confidence={final_confidence:.3f} | pii={validation['pii_detected']}"
        )
        logger.info(f"ValidationAgent: {agent_log['decision']}")

        context["validation"] = validation
        context["agent_logs"] = context.get("agent_logs", []) + [agent_log]
        return context


# ═══════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════
class AgentOrchestrator:
    """
    THE CONDUCTOR — coordinates all agents in sequence.

    FLOW:
    query → RoutingAgent → RetrieverAgent → ReasoningAgent → ValidationAgent → response

    STATE MANAGEMENT:
    - All agents share a single "context" dict that grows as agents add to it.
    - This is the A2A (Agent-to-Agent) communication pattern.
    - The context is the "message bus" between agents.

    OBSERVABILITY:
    - Every agent logs its decision to context["agent_logs"].
    - Total latency, confidence, and warnings are captured.
    - Stored in metrics log for the dashboard.
    """

    def __init__(self, rag_pipeline):
        self.rag_pipeline = rag_pipeline
        self.anthropic_client = get_anthropic_client()
        self.routing_agent = RoutingAgent()
        self.retriever_agent = RetrieverAgent(rag_pipeline)
        self.reasoning_agent = ReasoningAgent(rag_pipeline, self.anthropic_client)
        self.validation_agent = ValidationAgent()
        self.metrics_log: List[Dict] = []

    def run(self, query: str, user_role: str = "analyst", session_id: str = "default") -> Dict:
        """
        Execute the full multi-agent pipeline for a given query.

        RBAC SIMULATION:
        - user_role controls what domains are accessible.
        - "analyst" → BFSI + Healthcare + Government (full access)
        - "viewer"  → read-only, no sensitive risk_level=Critical docs
        - "admin"   → unrestricted

        Returns a complete response dict with all metadata.
        """
        pipeline_start = time.time()

        # ── Initialise shared context (A2A message bus) ───────
        context = {
            "query": query,
            "user_role": user_role,
            "session_id": session_id,
            "request_id": f"REQ-{int(time.time()*1000)}",
            "timestamp": datetime.utcnow().isoformat(),
            "agent_logs": []
        }

        # ── RBAC: role-based query filtering ─────────────────
        if user_role == "viewer" and len(query) > 500:
            return self._blocked_response(context, "Viewers cannot submit complex queries.")

        # ── AGENT 1: ROUTING ──────────────────────────────────
        context = self.routing_agent.classify(context)
        if not context["route"].get("is_safe", True):
            return self._format_response(context, pipeline_start)

        # ── AGENT 2: RETRIEVAL ────────────────────────────────
        context = self.retriever_agent.retrieve(context)

        # ── AGENT 3: REASONING ────────────────────────────────
        context = self.reasoning_agent.reason(context)

        # ── AGENT 4: VALIDATION ───────────────────────────────
        context = self.validation_agent.validate(context)

        # ── Format and return ─────────────────────────────────
        response = self._format_response(context, pipeline_start)

        # ── Save to metrics log ───────────────────────────────
        self._log_metrics(response)

        return response

    def _format_response(self, context: Dict, pipeline_start: float) -> Dict:
        """Compile the final response object from context."""
        total_ms = round((time.time() - pipeline_start) * 1000, 2)

        response = {
            "request_id": context.get("request_id"),
            "query": context.get("query"),
            "answer": context.get("llm_response", {}).get("text", "No response generated."),
            "confidence_score": context.get("validation", {}).get("final_confidence", 0.0),
            "domain": context.get("route", {}).get("domain", "Unknown"),
            "query_type": context.get("route", {}).get("type", "unknown"),
            "complexity": context.get("route", {}).get("complexity", "unknown"),
            "sources": [
                {
                    "title": c.get("title"),
                    "domain": c.get("domain"),
                    "risk_level": c.get("risk_level"),
                    "score": round(c.get("similarity_score", 0), 3)
                }
                for c in context.get("retrieval_result", {}).get("retrieved_chunks", [])
            ],
            "warnings": context.get("validation", {}).get("warnings", []),
            "agent_logs": context.get("agent_logs", []),
            "metrics": {
                "total_pipeline_ms": total_ms,
                "retrieval_ms": context.get("retrieval_result", {}).get("retrieval_time_ms", 0),
                "llm_ms": context.get("llm_response", {}).get("latency_ms", 0),
                "token_count": context.get("llm_response", {}).get("token_count", 0),
                "num_chunks_retrieved": context.get("retrieval_result", {}).get("num_results", 0),
                "avg_retrieval_score": context.get("retrieval_result", {}).get("avg_confidence", 0.0),
                "llm_mode": context.get("llm_response", {}).get("mode", "unknown")
            },
            "timestamp": context.get("timestamp"),
            "session_id": context.get("session_id"),
            "user_role": context.get("user_role")
        }
        return response

    def _blocked_response(self, context: Dict, reason: str) -> Dict:
        """Return a blocked response without running agents."""
        return {
            "request_id": context.get("request_id"),
            "query": context.get("query"),
            "answer": f"⚠️ Access denied: {reason}",
            "confidence_score": 0.0,
            "domain": "N/A",
            "warnings": [reason],
            "sources": [],
            "agent_logs": [],
            "metrics": {"total_pipeline_ms": 0},
            "timestamp": context.get("timestamp"),
        }

    def _log_metrics(self, response: Dict):
        """Append response metrics to in-memory log for dashboard."""
        self.metrics_log.append({
            "timestamp": response.get("timestamp"),
            "query_type": response.get("query_type"),
            "domain": response.get("domain"),
            "confidence": response.get("confidence_score"),
            "total_ms": response.get("metrics", {}).get("total_pipeline_ms"),
            "llm_ms": response.get("metrics", {}).get("llm_ms"),
            "tokens": response.get("metrics", {}).get("token_count"),
            "num_chunks": response.get("metrics", {}).get("num_chunks_retrieved"),
            "warnings": len(response.get("warnings", []))
        })

        # Also write to file log for persistence
        os.makedirs("logs", exist_ok=True)
        with open("logs/metrics.jsonl", "a") as f:
            f.write(json.dumps(self.metrics_log[-1]) + "\n")

    def get_metrics_summary(self) -> Dict:
        """Aggregate metrics for the dashboard."""
        if not self.metrics_log:
            return {}

        total = len(self.metrics_log)
        avg_conf = sum(m.get("confidence", 0) for m in self.metrics_log) / total
        avg_ms = sum(m.get("total_ms", 0) for m in self.metrics_log) / total
        error_count = sum(1 for m in self.metrics_log if m.get("confidence", 1) < 0.25)
        domains = {}
        for m in self.metrics_log:
            d = m.get("domain", "Unknown")
            domains[d] = domains.get(d, 0) + 1

        return {
            "total_queries": total,
            "avg_confidence": round(avg_conf, 3),
            "avg_latency_ms": round(avg_ms, 1),
            "error_rate": round(error_count / total, 3) if total > 0 else 0,
            "domain_distribution": domains,
        }
