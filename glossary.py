"""Two-tier glossary for query expansion.
TIER 1  SITE_ABBR      : short form -> long form (Redd's site list, typos corrected)
TIER 2  CONTRACT_BRIDGE: site long form -> wording THIS CONTRACT FAMILY uses
                         (PROPOSED by coach -> Redd to verify before use)
Auto tier: definitions clause ('"X" or "Y" means') parsed at runtime."""

SITE_ABBR = {
    # contract / commercial
    "EMD": "Earnest Money Deposit", "BOQ": "Bill of Quantities",
    "PBG": "Performance Bank Guarantee", "ABG": "Advance Bank Guarantee",
    "BG": "Bank Guarantee", "LOI": "Letter of Intent", "LD": "Liquidated Damages",
    "DLP": "Defect Liability Period", "CRF": "Change Request Form",
    "VO": "Variation Order", "EOT": "Extension of Time",
    "COP": "Certificate of Payment", "NSC": "Nominated Sub Contractor",
    "GCC": "General Conditions of Contract", "SCC": "Special Conditions of Contract",
    "EPC": "Engineering Procurement Construction", "PMC": "Project Management Consultant",
    "CAR": "Contractor's All Risk Policy",
    # reporting
    "WPR": "Weekly Progress Review", "MPR": "Monthly Progress Review",
    # quality / standards
    "NCR": "Non-Conformance Report", "ITP": "Inspection and Testing Plan",
    "BIS": "Bureau of Indian Standards", "IS": "Indian Standard",
    # technical
    "RCC": "Reinforced Cement Concrete", "MEP": "Mechanical Electrical Plumbing",
    # safety
    "EHS": "Environment Health and Safety", "PPE": "Personal Protective Equipment",
    "OHSE": "Occupational Health Safety and Environment",
    # statutory
    "OC": "Occupation Certificate", "NOC": "No Objection Certificate",
    "O&M": "Operation and Maintenance",
}

# Same letters, different meaning by context -> NEVER auto-expand; ask or use context.
AMBIGUOUS = {
    "DPR": ["Daily Progress Report", "Detailed Project Report"],
    "PCC": ["Plain Cement Concrete", "Particular Conditions of Contract"],
    "CC":  ["Commencement Certificate", "Cement Concrete"],
    "CFO": ["Chief Fire Officer", "Chief Financial Officer"],
}

# Site phrase -> contract phrase. Overlapping words help BM25; the bridge supplies the rest.
CONTRACT_BRIDGE = {
    "defect liability period": "Defects Notification Period",
    "performance bank guarantee": "Performance Security",
    "liquidated damages": "Delay Damages",
    "extension of time": "extension of the Time for Completion notice of claim",
    "certificate of payment": "Interim Payment Certificate payment",
    "variation order": "Variation instructed by the Engineer",
    "special conditions of contract": "Particular Conditions",
    "general conditions of contract": "General Conditions",
    "interest": "financing charges",                       # D08: 7B refused 'interest on late payment'
    "cap": "shall not exceed",                             # D08: 'LD cap' vs 'shall not exceed 10%' 
    # deliberately NOT bridged: LOI. A Letter of Intent is NOT a Letter of Acceptance.
}


# ---------- Expansion (moved here from the D07 script so the app can import it cleanly)
import re as _re

def expand(q, abbr=None, bridge=None):
    """APPEND long forms / contract wording to the query; never replace the original words."""
    added = [long_ for short, long_ in (abbr or {}).items()
             if _re.search(rf"(?<![\w&]){_re.escape(short)}(?![\w&])", q)]
    text = (q + " " + " ".join(added)).lower()
    added += [v for k, v in (bridge or {}).items()          # whole words: 'cap' must not fire on 'capacity'
              if _re.search(rf"\b{_re.escape(k)}\b", text)]
    return q if not added else f"{q} ({'; '.join(added)})"
