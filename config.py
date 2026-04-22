"""Configuration constants for reconstruction fidelity experiments."""

from __future__ import annotations

MODEL_NAME = "claude-sonnet-4-6"
OUTPUT_DIR = "results"
SEED = 42

# ---------------------------------------------------------------------------
# Experimental design
# ---------------------------------------------------------------------------

REGIMES = ["R1", "R2", "R3", "R4", "R5", "FC_NL"]

PROMPTING_BASELINES = ["vanilla", "cot", "ce", "retrieval"]

# Valid (regime, prompting) combinations
VALID_COMBINATIONS: set[tuple[str, str]] = {
    ("R1", "vanilla"), ("R1", "cot"),
    ("R2", "vanilla"), ("R2", "cot"), ("R2", "ce"), ("R2", "retrieval"),
    ("R3", "vanilla"), ("R3", "cot"), ("R3", "ce"),
    ("R4", "vanilla"), ("R4", "cot"),
    ("R5", "vanilla"), ("R5", "cot"), ("R5", "ce"),
    ("FC_NL", "vanilla"), ("FC_NL", "cot"),
}

NOISE_LEVELS = [0, 1, 2, 3, 5, 8]

# ---------------------------------------------------------------------------
# Perturbation & ablation experiments
# ---------------------------------------------------------------------------

PERTURBATION_REGIMES = ["R4", "R5", "FC_NL"]
PERTURBATION_K = 5  # Number of perturbation variants per item

ABLATION_LEVELS = ["A1", "A2", "A3", "A4", "A5", "A6"]
ABLATION_REGIMES = ["R4", "R5", "FC_NL"]

# RF threshold grid for conditional accuracy analysis
RF_THRESHOLDS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# ---------------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------------

FINQA_DATA_DIR = "data/finqa"  # local cache for FinQA JSON files
CONTRACT_NLI_DATA_DIR = "data/contract_nli/contract-nli"  # local cache for Stanford JSON

# ---------------------------------------------------------------------------
# Retrieval baseline
# ---------------------------------------------------------------------------

BM25_TOP_K = 5

# ---------------------------------------------------------------------------
# Mediation analysis
# ---------------------------------------------------------------------------

BOOTSTRAP_N = 10_000
CONFIDENCE_LEVEL = 0.95
FDR_Q = 0.05

# ---------------------------------------------------------------------------
# Numeric tolerances
# ---------------------------------------------------------------------------

DEFAULT_TOLERANCE = 0.01

NUMERIC_TOLERANCES: dict[tuple[str, str], float] = {
    # FinQA
    ("finqa", "final_answer"): 0.005,
    ("finqa", "num_steps"): 0,
    ("finqa", "step_0_result"): 0.01,
    ("finqa", "step_1_result"): 0.01,
    ("finqa", "step_2_result"): 0.01,
    ("finqa", "step_3_result"): 0.01,
    ("finqa", "step_4_result"): 0.01,
    ("finqa", "step_5_result"): 0.01,
    # ContractNLI
    ("contract_nli", "num_evidence_spans"): 0,
}

# ---------------------------------------------------------------------------
# FinQA constants
# ---------------------------------------------------------------------------

FINQA_CONST_MAP: dict[str, float] = {
    "const_1": 1.0,
    "const_2": 2.0,
    "const_3": 3.0,
    "const_4": 4.0,
    "const_5": 5.0,
    "const_6": 6.0,
    "const_7": 7.0,
    "const_8": 8.0,
    "const_9": 9.0,
    "const_10": 10.0,
    "const_100": 100.0,
    "const_1000": 1000.0,
    "const_10000": 10000.0,
    "const_100000": 100000.0,
    "const_1000000": 1000000.0,
    "const_m1": -1.0,
}

# Table operators that take a single table-row argument
FINQA_TABLE_OPS = {"table_sum", "table_average", "table_max", "table_min"}

# ---------------------------------------------------------------------------
# ContractNLI hypothesis -> obligation type mapping
# ---------------------------------------------------------------------------

HYPOTHESIS_OBLIGATION_MAP: dict[str, str] = {
    "nda-1": "explicit_identification",
    "nda-2": "none_inclusion_non_technical",
    "nda-3": "inclusion_verbal_information",
    "nda-4": "limited_use",
    "nda-5": "sharing_with_employees",
    "nda-7": "sharing_with_third_parties",
    "nda-8": "notice_compelled_disclosure",
    "nda-10": "confidentiality_of_agreement",
    "nda-11": "no_reverse_engineering",
    "nda-12": "permissible_development_similar",
    "nda-13": "permissible_acquirement_similar",
    "nda-15": "no_licensing",
    "nda-16": "return_of_confidential_info",
    "nda-17": "permissible_copy",
    "nda-18": "no_solicitation",
    "nda-19": "survival_of_obligations",
    "nda-20": "permissible_post_agreement_possession",
}

# Party name normalization
PARTY_ALIASES: dict[str, str] = {
    "disclosing party": "disclosing_party",
    "discloser": "disclosing_party",
    "owner": "disclosing_party",
    "provider": "disclosing_party",
    "receiving party": "receiving_party",
    "recipient": "receiving_party",
    "company": "receiving_party",
    "contractor": "receiving_party",
}
