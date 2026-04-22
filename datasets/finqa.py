"""FinQA dataset loader and S* extraction pipeline.

Loads the FinQA financial reasoning dataset, parses gold reasoning programs,
resolves operand provenance, and produces DatasetItem instances with
structured ground truth state.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import config
from schemas import (
    DatasetItem,
    FinQAOperator,
    FinQAStructuredState,
    OperandSource,
    ProgramStep,
    SourceType,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Number parsing
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(
    r"^[($]*\s*-?\s*[\d,]+\.?\d*\s*[)%]?\s*$"
)


def str_to_num(text: str) -> float | None:
    """Parse a financial number string to float.

    Handles: $, %, commas, parenthetical negatives, leading/trailing whitespace.
    Percentages kept as raw values (7.9, not 0.079) matching FinQA convention.
    Returns None if not parseable.
    """
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    if not s or s in ("n/a", "-", "--", "—", ""):
        return None

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()

    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()

    try:
        val = float(s)
        return -val if negative else val
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Program parsing
# ---------------------------------------------------------------------------

_OP_MAP: dict[str, FinQAOperator] = {op.value: op for op in FinQAOperator}


def _tokenize_program(program_str: str) -> list[list[str]]:
    """Split a program string into steps, each as [operator, arg1, arg2?].

    Input: "subtract(7.9, 7.5), divide(#0, 7.5), multiply(#1, const_100)"
    Output: [["subtract", "7.9", "7.5"], ["divide", "#0", "7.5"], ["multiply", "#1", "const_100"]]
    """
    steps: list[list[str]] = []
    program_str = program_str.strip()
    if not program_str:
        return steps

    # Split on '), ' to get individual operations
    # Handle both "op(a, b), op(c, d)" and "op(a, b) , op(c, d)" formats
    raw_steps = re.split(r"\)\s*,\s*", program_str)

    for i, raw in enumerate(raw_steps):
        raw = raw.strip().rstrip(")")
        match = re.match(r"(\w+)\(\s*(.+)", raw)
        if not match:
            raise ValueError(f"Cannot parse program step: '{raw}'")
        op_name = match.group(1).strip()
        args_str = match.group(2).strip()
        args = [a.strip() for a in args_str.split(",")]
        steps.append([op_name] + args)

    return steps


def _resolve_arg(
    token: str,
    intermediate_results: dict[str, float],
    table: list[list[str]],
    all_text: list[str],
    gold_inds: dict[str, str],
) -> OperandSource:
    """Resolve a single program argument token to an OperandSource."""
    # Intermediate reference
    if token.startswith("#"):
        idx = token
        val = intermediate_results.get(idx)
        if val is None:
            raise ValueError(f"Unresolved intermediate reference: {token}")
        return OperandSource(
            source_type=SourceType.INTERMEDIATE,
            raw_token=token,
            resolved_value=val,
        )

    # Constant
    if token.startswith("const_"):
        val = config.FINQA_CONST_MAP.get(token)
        if val is None:
            raise ValueError(f"Unknown constant: {token}")
        return OperandSource(
            source_type=SourceType.CONSTANT,
            raw_token=token,
            resolved_value=val,
            constant_name=token,
        )

    # Numeric literal -- resolve provenance
    val = str_to_num(token)
    if val is None:
        # Try as plain float
        try:
            val = float(token)
        except ValueError:
            raise ValueError(f"Cannot parse operand token: {token}")

    return _resolve_numeric_source(token, val, table, all_text, gold_inds)


def _resolve_numeric_source(
    raw_token: str,
    value: float,
    table: list[list[str]],
    all_text: list[str],
    gold_inds: dict[str, str],
) -> OperandSource:
    """Map a numeric value back to its table cell or text span source."""
    # Try gold_inds table entries first
    for key, text in gold_inds.items():
        if key.startswith("table_"):
            row_idx = int(key.split("_")[1])
            if row_idx < len(table):
                row = table[row_idx]
                for col_idx, cell in enumerate(row):
                    cell_val = str_to_num(cell)
                    if cell_val is not None and abs(cell_val - value) < 1e-6:
                        header = table[0][col_idx] if col_idx < len(table[0]) else None
                        row_label = row[0] if row else None
                        return OperandSource(
                            source_type=SourceType.TABLE,
                            raw_token=raw_token,
                            resolved_value=value,
                            table_row=row_idx,
                            table_col=col_idx,
                            cell_text=cell,
                            header=header,
                            row_label=row_label,
                        )

    # Try gold_inds text entries
    for key, text in gold_inds.items():
        if key.startswith("text_"):
            text_idx = int(key.split("_")[1])
            # Search for value in text
            nums_in_text = re.findall(r"[\d,]+\.?\d*", text)
            for n_str in nums_in_text:
                n_val = str_to_num(n_str)
                if n_val is not None and abs(n_val - value) < 1e-6:
                    return OperandSource(
                        source_type=SourceType.TEXT,
                        raw_token=raw_token,
                        resolved_value=value,
                        text_index=text_idx,
                        text_span=text,
                    )

    # Fallback: full table scan
    for row_idx, row in enumerate(table):
        for col_idx, cell in enumerate(row):
            cell_val = str_to_num(cell)
            if cell_val is not None and abs(cell_val - value) < 1e-6:
                header = table[0][col_idx] if col_idx < len(table[0]) else None
                row_label = row[0] if row else None
                return OperandSource(
                    source_type=SourceType.TABLE,
                    raw_token=raw_token,
                    resolved_value=value,
                    table_row=row_idx,
                    table_col=col_idx,
                    cell_text=cell,
                    header=header,
                    row_label=row_label,
                )

    # Fallback: full text scan
    for text_idx, text in enumerate(all_text):
        nums_in_text = re.findall(r"[\d,]+\.?\d*", text)
        for n_str in nums_in_text:
            n_val = str_to_num(n_str)
            if n_val is not None and abs(n_val - value) < 1e-6:
                return OperandSource(
                    source_type=SourceType.TEXT,
                    raw_token=raw_token,
                    resolved_value=value,
                    text_index=text_idx,
                    text_span=text,
                )

    # Last resort: unresolved source
    logger.warning("Could not resolve source for token=%s value=%s", raw_token, value)
    return OperandSource(
        source_type=SourceType.TEXT,
        raw_token=raw_token,
        resolved_value=value,
    )


# ---------------------------------------------------------------------------
# Program execution
# ---------------------------------------------------------------------------

def execute_step(
    op: FinQAOperator,
    arg1: float,
    arg2: float | None,
) -> float:
    """Execute one arithmetic step."""
    if op == FinQAOperator.ADD:
        return arg1 + arg2
    if op == FinQAOperator.SUBTRACT:
        return arg1 - arg2
    if op == FinQAOperator.MULTIPLY:
        return arg1 * arg2
    if op == FinQAOperator.DIVIDE:
        if arg2 == 0:
            return float("inf")
        return arg1 / arg2
    if op == FinQAOperator.EXP:
        return arg1 ** arg2
    if op == FinQAOperator.GREATER:
        return 1.0 if arg1 > arg2 else 0.0
    raise ValueError(f"Unsupported operator for two-arg execution: {op}")


def parse_and_execute_program(
    program_str: str,
    table: list[list[str]],
    pre_text: list[str],
    post_text: list[str],
    gold_inds: dict[str, str],
) -> list[ProgramStep]:
    """Parse a FinQA program string and execute it, returning all steps."""
    all_text = list(pre_text) + list(post_text)
    steps_tokens = _tokenize_program(program_str)
    intermediate_results: dict[str, float] = {}
    program_steps: list[ProgramStep] = []

    for step_idx, tokens in enumerate(steps_tokens):
        op_name = tokens[0]
        op = _OP_MAP.get(op_name)
        if op is None:
            raise ValueError(f"Unknown operator: {op_name}")

        if op_name in config.FINQA_TABLE_OPS:
            # Table aggregation ops: single arg is a table row reference
            # For simplicity, we handle these as special cases
            arg1_source = _resolve_arg(
                tokens[1], intermediate_results, table, all_text, gold_inds
            )
            result = arg1_source.resolved_value  # Simplified; real impl would aggregate
            step = ProgramStep(
                step_index=step_idx,
                operator=op,
                arg1=arg1_source,
                arg2=None,
                result=round(result, 5),
                result_ref=f"#{step_idx}",
            )
        else:
            arg1_source = _resolve_arg(
                tokens[1], intermediate_results, table, all_text, gold_inds
            )
            arg2_source = _resolve_arg(
                tokens[2], intermediate_results, table, all_text, gold_inds
            ) if len(tokens) > 2 else None

            arg2_val = arg2_source.resolved_value if arg2_source else None
            result = execute_step(op, arg1_source.resolved_value, arg2_val)
            step = ProgramStep(
                step_index=step_idx,
                operator=op,
                arg1=arg1_source,
                arg2=arg2_source,
                result=round(result, 5),
                result_ref=f"#{step_idx}",
            )

        intermediate_results[f"#{step_idx}"] = step.result
        program_steps.append(step)

    return program_steps


# ---------------------------------------------------------------------------
# S* construction
# ---------------------------------------------------------------------------

def build_structured_state(
    example_id: str,
    question: str,
    program_steps: list[ProgramStep],
    gold_inds: dict[str, str],
    exe_ans: float,
) -> FinQAStructuredState:
    """Build the full structured state from parsed program steps."""
    operands: list[OperandSource] = []
    seen_tokens: set[str] = set()
    for step in program_steps:
        for src in [step.arg1, step.arg2]:
            if src is not None and src.raw_token not in seen_tokens:
                if src.source_type != SourceType.INTERMEDIATE:
                    operands.append(src)
                    seen_tokens.add(src.raw_token)

    source_table_cells = [
        {
            "row": op.table_row,
            "col": op.table_col,
            "header": op.header,
            "row_label": op.row_label,
            "value": op.resolved_value,
        }
        for op in operands
        if op.source_type == SourceType.TABLE
    ]

    source_text_spans = [
        {
            "text_index": op.text_index,
            "span_text": op.text_span,
            "extracted_value": op.resolved_value,
        }
        for op in operands
        if op.source_type == SourceType.TEXT and op.text_span is not None
    ]

    constants_used = [
        op.constant_name
        for op in operands
        if op.source_type == SourceType.CONSTANT and op.constant_name
    ]

    return FinQAStructuredState(
        example_id=example_id,
        question=question,
        operands=operands,
        source_table_cells=source_table_cells,
        source_text_spans=source_text_spans,
        constants_used=constants_used,
        program_steps=program_steps,
        num_steps=len(program_steps),
        operators_used=[s.operator.value for s in program_steps],
        final_answer=exe_ans,
        gold_support_keys=sorted(gold_inds.keys()),
        gold_support_texts=list(gold_inds.values()),
    )


# ---------------------------------------------------------------------------
# Flatten to DatasetItem ground_truth
# ---------------------------------------------------------------------------

def _source_key(op: OperandSource) -> str:
    """Canonical source key for an operand."""
    if op.source_type == SourceType.TABLE and op.table_row is not None:
        return f"table_{op.table_row}_{op.table_col}"
    if op.source_type == SourceType.TEXT and op.text_index is not None:
        return f"text_{op.text_index}"
    if op.source_type == SourceType.CONSTANT and op.constant_name:
        return op.constant_name
    return f"unknown_{op.raw_token}"


def flatten_state(
    state: FinQAStructuredState,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], dict[str, float]]:
    """Flatten FinQAStructuredState into (ground_truth, schema, descriptions, weights)."""
    gt: dict[str, Any] = {}
    schema: dict[str, str] = {}
    descs: dict[str, str] = {}
    weights: dict[str, float] = {}

    # Static fields
    gt["operand_values"] = sorted(
        [str(round(op.resolved_value, 6)) for op in state.operands]
    )
    schema["operand_values"] = "list"
    descs["operand_values"] = "Numeric values extracted from context used as operands"

    gt["operand_sources"] = sorted([_source_key(op) for op in state.operands])
    schema["operand_sources"] = "list"
    descs["operand_sources"] = "Source locations of operands (table_row_col, text_idx, or constant)"

    gt["operators_used"] = [s.operator.value for s in state.program_steps]
    schema["operators_used"] = "list"
    descs["operators_used"] = "Arithmetic operators in execution order"

    gt["num_steps"] = state.num_steps
    schema["num_steps"] = "numeric"
    descs["num_steps"] = "Number of reasoning steps in the program"

    gt["final_answer"] = state.final_answer
    schema["final_answer"] = "numeric"
    descs["final_answer"] = "Final numeric answer"

    gt["gold_support_keys"] = sorted(state.gold_support_keys)
    schema["gold_support_keys"] = "list"
    descs["gold_support_keys"] = "Keys of supporting facts from context"

    # Base weights for static fields
    weights["final_answer"] = 0.25
    weights["operators_used"] = 0.20
    weights["operand_values"] = 0.15
    weights["operand_sources"] = 0.10
    weights["num_steps"] = 0.05
    weights["gold_support_keys"] = 0.05

    # Per-step fields (share 0.20 budget)
    n_steps = state.num_steps
    per_step_weight = 0.20 / max(n_steps * 2, 1)  # 2 fields per step

    for step in state.program_steps:
        op_key = f"step_{step.step_index}_operator"
        res_key = f"step_{step.step_index}_result"

        gt[op_key] = step.operator.value
        schema[op_key] = "categorical"
        descs[op_key] = f"Operator used in step {step.step_index}"
        weights[op_key] = per_step_weight

        gt[res_key] = round(step.result, 5)
        schema[res_key] = "numeric"
        descs[res_key] = f"Intermediate result after step {step.step_index}"
        weights[res_key] = per_step_weight

    # Normalize weights to sum to 1.0
    w_total = sum(weights.values())
    if w_total > 0:
        weights = {k: v / w_total for k, v in weights.items()}

    return gt, schema, descs, weights


# ---------------------------------------------------------------------------
# Context construction
# ---------------------------------------------------------------------------

def table_to_markdown(table: list[list[str]]) -> str:
    """Convert FinQA table (list of lists) to markdown format."""
    if not table:
        return ""
    lines = []
    # Header
    lines.append("| " + " | ".join(table[0]) + " |")
    lines.append("| " + " | ".join(["---"] * len(table[0])) + " |")
    # Data rows
    for row in table[1:]:
        # Pad row if shorter than header
        padded = row + [""] * (len(table[0]) - len(row))
        lines.append("| " + " | ".join(padded[:len(table[0])]) + " |")
    return "\n".join(lines)


def build_context(
    pre_text: list[str],
    table: list[list[str]],
    post_text: list[str],
) -> str:
    """Build the full context string from FinQA components."""
    parts = []
    if pre_text:
        parts.append("\n\n".join(pre_text))
    if table:
        parts.append(table_to_markdown(table))
    if post_text:
        parts.append("\n\n".join(post_text))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Gold evidence extraction (for R3)
# ---------------------------------------------------------------------------

def extract_gold_evidence(
    gold_inds: dict[str, str],
    table: list[list[str]],
) -> list[str]:
    """Extract gold evidence texts from gold_inds.

    For text entries, returns the text directly.
    For table entries, returns the table row as a formatted string.
    """
    evidence: list[str] = []
    for key in sorted(gold_inds.keys()):
        if key.startswith("text_"):
            evidence.append(gold_inds[key])
        elif key.startswith("table_"):
            row_idx = int(key.split("_")[1])
            if row_idx < len(table):
                header = table[0] if table else []
                row = table[row_idx]
                if header:
                    pairs = [
                        f"{header[i]}: {row[i]}"
                        for i in range(min(len(header), len(row)))
                    ]
                    evidence.append("; ".join(pairs))
                else:
                    evidence.append("; ".join(row))
    return evidence


# ---------------------------------------------------------------------------
# Main generation entry point
# ---------------------------------------------------------------------------

def _parse_single_example(
    raw: dict,
    idx: int,
    split: str,
) -> DatasetItem | None:
    """Process one raw FinQA example into a DatasetItem. Returns None on failure."""
    try:
        qa = raw.get("qa", raw)  # Handle both nested and flat formats
        if isinstance(qa, dict):
            question = qa.get("question", "")
            program_str = qa.get("program", "")
            exe_ans = qa.get("exe_ans", 0)
            gold_inds = qa.get("gold_inds", {})
        else:
            question = raw.get("question", "")
            program_str = raw.get("program", "")
            exe_ans = raw.get("exe_ans", 0)
            gold_inds = raw.get("gold_inds", {})

        table = raw.get("table", [])
        pre_text = raw.get("pre_text", [])
        post_text = raw.get("post_text", [])
        example_id = raw.get("id", f"{split}_{idx}")

        if not program_str or not question:
            logger.warning("Skipping %s: empty program or question", example_id)
            return None

        # Parse and execute
        try:
            exe_ans_float = float(exe_ans)
        except (ValueError, TypeError):
            logger.warning("Skipping %s: non-numeric exe_ans=%s", example_id, exe_ans)
            return None

        program_steps = parse_and_execute_program(
            program_str, table, pre_text, post_text, gold_inds
        )

        # Verify execution result
        if program_steps:
            computed = program_steps[-1].result
            if abs(computed - exe_ans_float) > 1e-4 and exe_ans_float != 0:
                rel_err = abs(computed - exe_ans_float) / abs(exe_ans_float)
                if rel_err > 0.01:
                    logger.warning(
                        "Skipping %s: execution mismatch computed=%.6f exe_ans=%.6f",
                        example_id, computed, exe_ans_float,
                    )
                    return None

        # Build S*
        state = build_structured_state(
            example_id, question, program_steps, gold_inds, exe_ans_float
        )

        # Flatten
        gt, schema, descs, field_weights = flatten_state(state)

        # Build context
        context = build_context(pre_text, table, post_text)

        # Gold evidence for R3
        gold_evidence = extract_gold_evidence(gold_inds, table)

        # Answer as string
        answer_str = str(round(exe_ans_float, 5))

        item_id = f"finqa_{split}_{idx}"
        return DatasetItem(
            id=f"{item_id}_base",
            base_id=item_id,
            domain="finqa",
            variant="base",
            context=context,
            question=question,
            schema=schema,
            schema_descriptions=descs,
            field_weights=field_weights,
            ground_truth=gt,
            answer=answer_str,
            answer_choices=[answer_str],  # Numeric; open-ended
            gold_evidence=gold_evidence,
            token_matched_context="",  # Populated by controls.py
            format_control_nl="",      # Populated by controls.py
        )

    except Exception as e:
        logger.warning("Skipping example %d in %s: %s", idx, split, e)
        return None


_SPLIT_FILE_MAP = {
    "train": "train.json",
    "dev": "dev.json",
    "validation": "dev.json",
    "test": "test.json",
}


def generate(
    data_dir: str | None = None,
    splits: list[str] | None = None,
    max_per_split: int | None = None,
) -> list[DatasetItem]:
    """Generate DatasetItems from FinQA.

    Args:
        data_dir: Path to FinQA JSON files. Defaults to config.FINQA_DATA_DIR.
        splits: Which splits to load. Defaults to ["dev"].
        max_per_split: Maximum examples per split (for testing/pilots).
    """
    import json as _json
    from pathlib import Path

    if data_dir is None:
        data_dir = config.FINQA_DATA_DIR
    if splits is None:
        splits = ["dev"]

    items: list[DatasetItem] = []
    skipped = 0

    for split in splits:
        filename = _SPLIT_FILE_MAP.get(split, f"{split}.json")
        path = Path(data_dir) / filename
        if not path.exists():
            raise FileNotFoundError(
                f"FinQA data not found at {path}. "
                f"Download from https://github.com/czyssrs/FinQA/tree/main/dataset "
                f"and place files in {data_dir}/"
            )
        with open(path, "r", encoding="utf-8") as f:
            raw_data = _json.load(f)

        for idx, raw in enumerate(raw_data):
            if max_per_split is not None and idx >= max_per_split:
                break

            item = _parse_single_example(raw, idx, split)
            if item is not None:
                items.append(item)
            else:
                skipped += 1

    logger.info(
        "FinQA: generated %d items, skipped %d across splits %s",
        len(items), skipped, splits,
    )
    return items
