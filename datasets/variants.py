"""Utilities for generating context variants from a base context.

Each function takes a base context string and returns a modified version.
Ground truth, question, and answer choices remain unchanged across variants.
"""

from __future__ import annotations
import random
import re
from schemas import DatasetItem


# ---------------------------------------------------------------------------
# Noise pools (10+ per domain for systematic noise-level experiments)
# ---------------------------------------------------------------------------

FINQA_NOISE = [
    "The client's account was opened on March 15, 2019, and has been in good standing since inception. All quarterly statements have been delivered electronically per the client's communication preferences. The account is classified as a non-discretionary advisory account.",
    "Market commentary: The Federal Reserve maintained its current interest rate target range at the most recent FOMC meeting. Committee members noted ongoing economic resilience while monitoring inflation indicators. Treasury yields remained relatively stable across the curve.",
    "The firm's compliance department completed its annual review of the client's account documentation and confirmed all KYC/AML requirements are current. The beneficial ownership form was last updated in Q3 of the previous year.",
    "A dividend reinvestment plan (DRIP) is active on the account for all equity holdings. Year-to-date, reinvested dividends total $1,247.83 across all positions. The client has not requested any changes to the DRIP enrollment.",
    "The custodian reported that all account transfers were completed within the standard T+1 settlement window. No failed trades or settlement exceptions were recorded during the review period.",
    "The company's investor relations team hosted its annual analyst day, presenting five-year strategic growth targets. Management emphasized continued investment in research and development while maintaining operating margin discipline.",
    "Foreign currency translation effects impacted reported revenue by approximately 2% during the period. The company employs a combination of natural hedges and forward contracts to manage currency exposure in its international operations.",
    "The audit committee reviewed the company's internal controls over financial reporting and found no material weaknesses. The review covered all significant accounts and disclosure areas in accordance with SOX Section 404 requirements.",
    "Capital expenditures for the quarter were primarily directed toward facility upgrades and information technology infrastructure. The company maintains a rolling three-year capital plan that is reviewed quarterly by the board.",
    "The company maintains credit facilities with a syndicate of banks totaling $2.5 billion. As of the period end, the revolving credit facility was undrawn and all financial covenants were in compliance.",
    "Management discussed the company's ESG initiatives, highlighting progress toward carbon neutrality targets and workforce diversity goals. The sustainability report is expected to be published in the second quarter.",
]

CONTRACT_NLI_NOISE = [
    "Both parties acknowledge that this Agreement has been negotiated at arm's length and that each party has had the opportunity to seek independent legal counsel prior to execution. The Agreement shall be binding upon and inure to the benefit of the successors and permitted assigns of the parties.",
    "All notices required under this Agreement shall be in writing and delivered by certified mail or nationally recognized overnight courier to the addresses set forth on the signature page. Electronic mail notification shall be considered supplementary and not a substitute for formal written notice.",
    "The Provider shall maintain during the term of this Agreement comprehensive general liability insurance with limits of not less than $2,000,000 per occurrence and $5,000,000 aggregate, and shall provide certificates of insurance upon request.",
    "Each party represents and warrants that it has full power and authority to enter into this Agreement and to perform its obligations hereunder. The execution and delivery of this Agreement does not conflict with any other agreement to which either party is bound.",
    "The parties agree that all intellectual property created in the performance of services under this Agreement shall be considered work-for-hire and shall be the exclusive property of the Client, except for pre-existing intellectual property of the Provider.",
    "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, without regard to its conflict of laws principles. Any disputes arising hereunder shall be resolved in the state or federal courts located in Wilmington, Delaware.",
    "Neither party shall be liable for any failure or delay in performing its obligations under this Agreement to the extent that such failure or delay results from circumstances beyond its reasonable control, including acts of God, natural disasters, or government actions.",
    "The Provider shall comply with all applicable federal, state, and local laws, regulations, and ordinances in performing its obligations under this Agreement, including but not limited to employment, health and safety, and environmental laws.",
    "Upon termination of this Agreement for any reason, each party shall promptly return to the other party all property, materials, and documents belonging to the other party that are in its possession or control.",
    "This Agreement, together with all exhibits and schedules attached hereto, constitutes the entire agreement between the parties with respect to the subject matter hereof and supersedes all prior negotiations, representations, and agreements.",
    "The waiver by either party of a breach of any provision of this Agreement shall not operate or be construed as a waiver of any subsequent breach. No waiver shall be effective unless made in writing and signed by an authorized representative.",
]

NOISE_BY_DOMAIN: dict[str, list[str]] = {
    "finqa": FINQA_NOISE,
    "contract_nli": CONTRACT_NLI_NOISE,
}


# ---------------------------------------------------------------------------
# Noise injection (parameterized level)
# ---------------------------------------------------------------------------

def inject_noise(
    context: str,
    domain: str,
    n_paragraphs: int = 3,
    seed: int = 42,
) -> str:
    """Insert irrelevant but domain-plausible paragraphs into the context.

    Args:
        context: Base context string.
        domain: Domain key for selecting noise pool.
        n_paragraphs: Number of distractor paragraphs to insert.
        seed: Random seed for reproducibility.
    """
    rng = random.Random(seed)
    noise_pool = NOISE_BY_DOMAIN.get(domain, FINQA_NOISE)
    n = min(n_paragraphs, len(noise_pool))
    if n == 0:
        return context
    noise = rng.sample(noise_pool, n)

    paragraphs = re.split(r"\n\n+", context.strip())
    if len(paragraphs) < 2:
        paragraphs = context.strip().split("\n")

    # Insert noise paragraphs at evenly spaced positions
    result = list(paragraphs)
    for i, n_para in enumerate(noise):
        pos = min((i + 1) * (len(result) // (len(noise) + 1)), len(result))
        result.insert(pos, n_para)

    return "\n\n".join(result)


# ---------------------------------------------------------------------------
# Reordering
# ---------------------------------------------------------------------------

def reorder_paragraphs(context: str, seed: int = 42) -> str:
    """Scramble paragraph order while keeping each paragraph intact."""
    rng = random.Random(seed)
    paragraphs = re.split(r"\n\n+", context.strip())
    rng.shuffle(paragraphs)
    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------
# Variant factory
# ---------------------------------------------------------------------------

def make_variants(
    base_id: str,
    domain: str,
    base_context: str,
    question: str,
    schema: dict,
    schema_descriptions: dict,
    field_weights: dict,
    ground_truth: dict,
    answer: str,
    answer_choices: list[str],
    gold_evidence: list[str] | None = None,
    token_matched_context: str = "",
    format_control_nl: str = "",
) -> list[DatasetItem]:
    """Generate base + 2 variant DatasetItems from a single task specification.

    Generates: base, noisy, reordered.
    (Paraphrased omitted for real datasets -- requires LLM paraphrasing.)
    """
    if gold_evidence is None:
        gold_evidence = []

    common = dict(
        base_id=base_id,
        domain=domain,
        question=question,
        schema=schema,
        schema_descriptions=schema_descriptions,
        field_weights=field_weights,
        ground_truth=ground_truth,
        answer=answer,
        answer_choices=answer_choices,
        gold_evidence=gold_evidence,
        token_matched_context=token_matched_context,
        format_control_nl=format_control_nl,
    )

    return [
        DatasetItem(id=f"{base_id}_base", variant="base", context=base_context, **common),
        DatasetItem(id=f"{base_id}_noisy", variant="noisy",
                    context=inject_noise(base_context, domain), **common),
        DatasetItem(id=f"{base_id}_reordered", variant="reordered",
                    context=reorder_paragraphs(base_context), **common),
    ]
