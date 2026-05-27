"""
data_generator.py
=================
Generates a 2000-row enterprise dataset spanning BFSI, Healthcare, and Government domains.

WHY THIS FILE EXISTS:
- RAG needs a knowledge base to search over. Without real documents, there is nothing to retrieve.
- We simulate realistic enterprise records so the chatbot has meaningful content to answer from.
- Each row becomes a "document" in our vector store.

HOW IT WORKS:
- We use Python's random + Faker-like logic to produce realistic but synthetic data.
- The CSV is saved to data/enterprise_knowledge_base.csv
- This CSV is later loaded by rag_pipeline.py for ingestion.
"""

import pandas as pd
import random
import os
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# SEED for reproducibility
# ─────────────────────────────────────────────
random.seed(42)

# ─────────────────────────────────────────────
# DOMAIN DEFINITIONS
# Each domain has its own set of record types,
# policies, and vocabulary — mimicking real enterprise data.
# ─────────────────────────────────────────────

DOMAINS = ["BFSI", "Healthcare", "Government"]

BFSI_TITLES = [
    "KYC Compliance Policy", "AML Transaction Monitoring Guide", "Credit Risk Framework",
    "Loan Origination SOP", "Fraud Detection Playbook", "Basel III Capital Requirements",
    "FATF Recommendation Compliance", "Digital Onboarding Policy", "Account Closure Procedure",
    "Interest Rate Risk Management", "Mortgage Underwriting Guidelines", "Trade Finance SOP",
    "ATM Reconciliation Policy", "SWIFT Payment Processing Guide", "PCI-DSS Controls Overview"
]

HEALTHCARE_TITLES = [
    "Patient Admission Protocol", "Clinical Data Privacy Policy (HIPAA)", "ICU Escalation Guidelines",
    "Drug Dispensing SOP", "Electronic Health Record Management", "Surgical Consent Form Policy",
    "Infection Control Framework", "Radiology Reporting Standards", "Telemedicine Service Guidelines",
    "Insurance Claims Processing SOP", "Laboratory Test Ordering Policy", "Discharge Summary Standards",
    "Nursing Care Plan Template", "Medical Device Calibration Policy", "Adverse Event Reporting"
]

GOVT_TITLES = [
    "Public Procurement Policy", "Citizen Data Protection Act", "Tax Filing Guidelines",
    "Social Welfare Scheme Eligibility", "Infrastructure Tender SOP", "National ID Issuance Policy",
    "RTI Response Framework", "Border Control Procedures", "Government IT Security Policy",
    "Land Records Management SOP", "Pension Disbursement Guidelines", "Vehicle Registration Policy",
    "Emergency Response Protocol", "Grant Disbursement Framework", "Audit Compliance Checklist"
]

STATUSES = ["Active", "Under Review", "Archived", "Draft", "Superseded"]
RISK_LEVELS = ["Low", "Medium", "High", "Critical"]
OWNERS = [
    "Risk & Compliance Team", "IT Security", "Operations", "Legal", "Finance",
    "HR & Admin", "Data Governance", "Audit", "Customer Experience", "Technology"
]
TAGS = [
    "compliance", "risk", "fraud", "data-privacy", "sop", "policy",
    "audit", "security", "governance", "operations", "clinical", "financial"
]
REGIONS = ["APAC", "EMEA", "AMER", "India", "Singapore", "US", "UK", "Australia"]

# ─────────────────────────────────────────────
# CONTENT TEMPLATES
# These simulate the "body" of an enterprise document.
# In RAG, this text gets chunked and embedded.
# ─────────────────────────────────────────────

CONTENT_TEMPLATES = {
    "BFSI": [
        "This policy mandates that all customer onboarding activities comply with AML/CFT regulations. "
        "All high-risk customers must undergo Enhanced Due Diligence (EDD) before account activation. "
        "Transaction monitoring thresholds are set at $10,000 for cash and $50,000 for wire transfers. "
        "Suspicious Activity Reports (SARs) must be filed within 30 days of detection.",

        "Credit risk assessments must be conducted quarterly using the internal rating model. "
        "Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD) "
        "must be documented. Loans above $500,000 require dual approval from the Risk Committee. "
        "Collateral valuation must be refreshed annually.",

        "All payment processing must adhere to PCI-DSS Level 1 standards. Card data must never "
        "be stored in plaintext. Tokenisation is mandatory for card-on-file transactions. "
        "Penetration testing must be conducted annually by a certified QSA vendor.",
    ],
    "Healthcare": [
        "Patient admission must follow the standard triage protocol. All patients presenting with "
        "chest pain must receive an ECG within 10 minutes of arrival. Allergy information must be "
        "verified before any medication is administered. Informed consent must be obtained and documented.",

        "HIPAA compliance requires that all Protected Health Information (PHI) be encrypted at rest "
        "and in transit. Access to EHR systems is governed by Role-Based Access Control (RBAC). "
        "Audit logs must be retained for a minimum of 6 years. Breach notification must occur within 60 days.",

        "Clinical staff must complete mandatory infection control training annually. Hand hygiene "
        "compliance is monitored via direct observation audits. PPE protocols must be followed in all "
        "high-risk areas. Environmental cleaning schedules must be documented and signed off by supervisors.",
    ],
    "Government": [
        "All public procurement above $50,000 must follow an open tender process. Bid evaluation "
        "committees must comprise at least 3 members with no conflict of interest. Award decisions "
        "must be published on the government procurement portal within 14 days of contract signing.",

        "Citizen data collected through government portals is governed by the Personal Data Protection Act. "
        "Data minimisation principles apply — only data necessary for service delivery may be collected. "
        "Retention periods are capped at 5 years unless specified by law. Citizens may request data deletion.",

        "Emergency response protocols are activated upon declaration of a national emergency. "
        "Incident Command System (ICS) structure must be established within 2 hours. "
        "All inter-agency communications must be logged. Resource deployment must follow the pre-approved "
        "National Response Framework (NRF).",
    ]
}

def random_date(start_year=2019, end_year=2024):
    """Generate a random date string."""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    return (start + timedelta(days=random.randint(0, delta.days))).strftime("%Y-%m-%d")

def generate_dataset(n=2000, output_path="data/enterprise_knowledge_base.csv"):
    """
    Generate n rows of synthetic enterprise data across BFSI, Healthcare, Government.

    COLUMNS (10):
    1.  record_id        - Unique identifier for each document/record
    2.  domain           - Business domain (BFSI / Healthcare / Government)
    3.  title            - Document/policy title
    4.  content          - Main body text (this is what gets embedded in RAG)
    5.  owner            - Responsible team/department
    6.  status           - Document lifecycle status
    7.  risk_level       - Risk classification
    8.  region           - Geographic applicability
    9.  created_date     - When the document was created
    10. tags             - Comma-separated topic tags for metadata filtering

    WHY THESE COLUMNS:
    - `content` is the core — it's what the LLM will use to answer questions.
    - `domain`, `tags`, `risk_level` enable METADATA FILTERING in retrieval
      (e.g., "only search BFSI docs tagged 'compliance'").
    - `status` lets us filter out 'Archived' or 'Draft' docs in production.
    - `owner` and `region` add governance context to responses.
    """
    records = []

    for i in range(n):
        domain = random.choice(DOMAINS)

        # Pick title based on domain
        if domain == "BFSI":
            title = random.choice(BFSI_TITLES)
        elif domain == "Healthcare":
            title = random.choice(HEALTHCARE_TITLES)
        else:
            title = random.choice(GOVT_TITLES)

        # Pick content template for the domain, add title context
        base_content = random.choice(CONTENT_TEMPLATES[domain])
        content = f"[{title}] {base_content}"

        # Random metadata
        owner = random.choice(OWNERS)
        status = random.choice(STATUSES)
        risk_level = random.choice(RISK_LEVELS)
        region = random.choice(REGIONS)
        created_date = random_date()
        tags = ", ".join(random.sample(TAGS, k=random.randint(2, 4)))

        records.append({
            "record_id": f"REC-{str(i+1).zfill(5)}",
            "domain": domain,
            "title": title,
            "content": content,
            "owner": owner,
            "status": status,
            "risk_level": risk_level,
            "region": region,
            "created_date": created_date,
            "tags": tags
        })

    df = pd.DataFrame(records)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"✅ Dataset generated: {n} rows → {output_path}")
    print(f"   Domain distribution:\n{df['domain'].value_counts().to_string()}")
    print(f"   Status distribution:\n{df['status'].value_counts().to_string()}")
    return df

# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_dataset(n=2000)
    print("\nSample records:")
    print(df[["record_id", "domain", "title", "status", "risk_level"]].head(5).to_string(index=False))
