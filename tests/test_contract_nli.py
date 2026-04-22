"""Tests for ContractNLI dataset loading and S* extraction."""

from __future__ import annotations
import pytest

from datasets.contract_nli import (
    extract_evidence_spans,
    extract_parties,
    extract_temporal_constraint,
    extract_has_exception,
    build_hypothesis_annotation,
    flatten_annotation,
    CONTRACT_NLI_SCHEMA,
    CONTRACT_NLI_WEIGHTS,
)
from schemas import NLILabel


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

class TestExtractParties:
    def test_disclosing_party(self):
        parties = extract_parties("The Disclosing Party shall provide...")
        assert "disclosing_party" in parties

    def test_receiving_party(self):
        parties = extract_parties("The Receiving Party agrees to...")
        assert "receiving_party" in parties

    def test_both_parties(self):
        parties = extract_parties("The Disclosing Party provides to the Receiving Party...")
        assert "disclosing_party" in parties
        assert "receiving_party" in parties

    def test_recipient_alias(self):
        parties = extract_parties("The Recipient shall not disclose...")
        assert "receiving_party" in parties

    def test_no_parties(self):
        parties = extract_parties("This agreement is binding.")
        assert parties == []


class TestExtractTemporal:
    def test_years(self):
        assert extract_temporal_constraint("for a period of 5 years") == "limited"

    def test_months(self):
        assert extract_temporal_constraint("within 6 months") == "limited"

    def test_perpetual(self):
        assert extract_temporal_constraint("obligations survive termination indefinitely") == "perpetual"

    def test_during_term(self):
        assert extract_temporal_constraint("during the term of this agreement") == "limited"

    def test_unspecified(self):
        assert extract_temporal_constraint("the party agrees") == "unspecified"

    def test_empty(self):
        assert extract_temporal_constraint("") == "none"


class TestExtractException:
    def test_except(self):
        assert extract_has_exception("except as required by law") == "yes"

    def test_unless(self):
        assert extract_has_exception("unless prior written consent") == "yes"

    def test_excluding(self):
        assert extract_has_exception("excluding publicly available info") == "yes"

    def test_no_exception(self):
        assert extract_has_exception("shall not disclose any information") == "no"

    def test_empty(self):
        assert extract_has_exception("") == "no"


# ---------------------------------------------------------------------------
# Evidence span extraction
# ---------------------------------------------------------------------------

class TestExtractEvidenceSpans:
    @pytest.fixture
    def sample_document(self):
        return {
            "id": "doc_001",
            "text": "First sentence. Second sentence. Third sentence.",
            "spans": [[0, 15], [16, 32], [33, 49]],
            "annotation_sets": [{
                "annotations": {
                    "nda-1": {
                        "choice": "Entailment",
                        "spans": [0, 2],
                    },
                    "nda-4": {
                        "choice": "NotMentioned",
                        "spans": [],
                    },
                }
            }],
        }

    def test_extracts_correct_spans(self, sample_document):
        spans = extract_evidence_spans(sample_document, "nda-1")
        assert len(spans) == 2
        assert spans[0].text == "First sentence."
        assert spans[1].text == "Third sentence."

    def test_empty_for_not_mentioned(self, sample_document):
        spans = extract_evidence_spans(sample_document, "nda-4")
        assert len(spans) == 0

    def test_missing_hypothesis(self, sample_document):
        spans = extract_evidence_spans(sample_document, "nda-99")
        assert len(spans) == 0


# ---------------------------------------------------------------------------
# S* construction
# ---------------------------------------------------------------------------

class TestBuildAnnotation:
    @pytest.fixture
    def sample_document(self):
        return {
            "id": "doc_001",
            "text": "The Receiving Party shall not disclose confidential information for 5 years.",
            "spans": [[0, 76]],
            "annotation_sets": [{
                "annotations": {
                    "nda-4": {
                        "choice": "Entailment",
                        "spans": [0],
                    },
                }
            }],
        }

    @pytest.fixture
    def sample_labels(self):
        return {
            "nda-4": {
                "hypothesis": "Receiving Party shall not disclose to third parties",
                "short_description": "Non-disclosure to third parties",
            }
        }

    def test_builds_annotation(self, sample_document, sample_labels):
        annot = build_hypothesis_annotation(sample_document, "nda-4", sample_labels)
        assert annot is not None
        assert annot.nli_label == NLILabel.ENTAILMENT
        assert annot.num_evidence_spans == 1
        assert "receiving_party" in annot.parties
        assert annot.temporal_constraint == "limited"
        assert annot.obligation_type == "limited_use"


# ---------------------------------------------------------------------------
# Flatten
# ---------------------------------------------------------------------------

class TestFlatten:
    def test_weight_sum(self):
        assert abs(sum(CONTRACT_NLI_WEIGHTS.values()) - 1.0) < 0.01

    def test_schema_completeness(self):
        assert set(CONTRACT_NLI_SCHEMA.keys()) == set(CONTRACT_NLI_WEIGHTS.keys())

    def test_flatten_entailment(self):
        from schemas import EvidenceSpan, HypothesisAnnotation

        annot = HypothesisAnnotation(
            document_id="doc1",
            hypothesis_key="nda-4",
            hypothesis_text="Test",
            hypothesis_short="Test short",
            nli_label=NLILabel.ENTAILMENT,
            evidence_spans=[EvidenceSpan(0, 0, 50, "The Receiving Party shall not disclose.")],
            num_evidence_spans=1,
            evidence_text_concatenated="The Receiving Party shall not disclose.",
            parties=["receiving_party"],
            obligation_type="must_not_disclose_third_party",
            temporal_constraint="unspecified",
            has_exception="no",
        )
        gt, schema, descs, weights = flatten_annotation(annot)

        assert gt["nli_label"] == "Entailment"
        assert gt["has_evidence"] == "yes"
        assert gt["num_evidence_spans"] == 1
        assert len(gt["evidence_texts"]) == 1
        assert abs(sum(weights.values()) - 1.0) < 0.01

    def test_flatten_not_mentioned(self):
        from schemas import HypothesisAnnotation

        annot = HypothesisAnnotation(
            document_id="doc2",
            hypothesis_key="nda-16",
            hypothesis_text="Test",
            hypothesis_short="Test",
            nli_label=NLILabel.NOT_MENTIONED,
            evidence_spans=[],
            num_evidence_spans=0,
            evidence_text_concatenated="",
            parties=[],
            obligation_type="non_disparagement",
            temporal_constraint="none",
            has_exception="no",
        )
        gt, schema, _, _ = flatten_annotation(annot)

        assert gt["nli_label"] == "NotMentioned"
        assert gt["has_evidence"] == "no"
        assert gt["num_evidence_spans"] == 0
        assert gt["evidence_texts"] == []
