"""Type definitions for dataset items and trial results."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypedDict


# ---------------------------------------------------------------------------
# Core experiment types (DatasetItem, TrialResult)
# ---------------------------------------------------------------------------

class DatasetItem(TypedDict):
    id: str                             # e.g. "finqa_train_0_base"
    base_id: str                        # e.g. "finqa_train_0" (groups variants)
    domain: str                         # "finqa" | "contract_nli"
    variant: str                        # "base" | "noisy" | "reordered" | "paraphrased"
    context: str                        # C -- raw natural language passage
    question: str                       # The question to answer
    schema: dict[str, str]              # field_name -> type ("categorical"|"numeric"|"list")
    schema_descriptions: dict[str, str] # field_name -> human-readable description
    field_weights: dict[str, float]     # field_name -> importance weight (sums to 1.0)
    ground_truth: dict[str, Any]        # S* -- ground truth state
    answer: str                         # A* -- correct answer string
    answer_choices: list[str]           # constrained vocabulary
    gold_evidence: list[str]            # gold evidence spans for R3
    token_matched_context: str          # token-matched NL of S* for R5
    format_control_nl: str              # S* as natural language prose (unconstrained length)


class TrialResult(TypedDict):
    item_id: str
    regime: str                         # "R1"|"R2"|"R3"|"R4"|"R5"|"FC_NL"
    prompting: str                      # "vanilla"|"cot"|"ce"|"retrieval"
    predicted_state: dict | None        # S_hat (None for non-extraction conditions)
    fidelity: float | None              # RF uniform (None when not measurable)
    fidelity_weighted: float | None     # RF weighted
    field_scores: dict[str, float] | None
    field_errors: dict[str, str] | None # field -> "missing"|"incorrect"|"partial"|"correct"
    predicted_answer: str
    correct: bool                       # 1[A == A*]
    raw_llm_output: str                 # raw model response for debugging


# ---------------------------------------------------------------------------
# FinQA domain types
# ---------------------------------------------------------------------------

class FinQAOperator(str, Enum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    EXP = "exp"
    GREATER = "greater"
    TABLE_SUM = "table_sum"
    TABLE_AVERAGE = "table_average"
    TABLE_MAX = "table_max"
    TABLE_MIN = "table_min"


class SourceType(str, Enum):
    TABLE = "table"
    TEXT = "text"
    CONSTANT = "constant"
    INTERMEDIATE = "intermediate"


@dataclass(frozen=True)
class OperandSource:
    """Where a numeric operand came from."""
    source_type: SourceType
    raw_token: str              # e.g. "7.9", "const_100", "#0"
    resolved_value: float       # the actual numeric value
    table_row: int | None = None
    table_col: int | None = None
    cell_text: str | None = None
    header: str | None = None
    row_label: str | None = None
    text_index: int | None = None
    text_span: str | None = None
    constant_name: str | None = None


@dataclass
class ProgramStep:
    """One step of the gold reasoning program."""
    step_index: int
    operator: FinQAOperator
    arg1: OperandSource
    arg2: OperandSource | None  # None for table_sum, table_average, etc.
    result: float
    result_ref: str             # "#0", "#1", etc.


@dataclass
class FinQAStructuredState:
    """Complete S* for one FinQA example."""
    example_id: str
    question: str
    operands: list[OperandSource]
    source_table_cells: list[dict]
    source_text_spans: list[dict]
    constants_used: list[str]
    program_steps: list[ProgramStep]
    num_steps: int
    operators_used: list[str]
    final_answer: float
    gold_support_keys: list[str]
    gold_support_texts: list[str]


# ---------------------------------------------------------------------------
# ContractNLI domain types
# ---------------------------------------------------------------------------

class NLILabel(str, Enum):
    ENTAILMENT = "Entailment"
    CONTRADICTION = "Contradiction"
    NOT_MENTIONED = "NotMentioned"


@dataclass(frozen=True)
class EvidenceSpan:
    """One evidence span from an NDA document."""
    span_index: int
    char_start: int
    char_end: int
    text: str


@dataclass
class HypothesisAnnotation:
    """S* for one (document, hypothesis) pair."""
    document_id: str
    hypothesis_key: str
    hypothesis_text: str
    hypothesis_short: str
    nli_label: NLILabel
    evidence_spans: list[EvidenceSpan]
    num_evidence_spans: int
    evidence_text_concatenated: str
    parties: list[str]
    obligation_type: str | None
    temporal_constraint: str | None
    has_exception: str | None
