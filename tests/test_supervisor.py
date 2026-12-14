from unittest.mock import MagicMock

import pytest

from backend.agents.supervisor import SupervisorAgent


@pytest.fixture
def supervisor():
    llm = MagicMock()
    llm.generate_json.side_effect = AssertionError("LLM should not be called")
    return SupervisorAgent(llm=llm)


@pytest.mark.parametrize("query,intent", [
    ("Does this DPA comply with GDPR Article 28?", "compliance_check"),
    ("Ist der Vertrag DSGVO-konform?", "compliance_check"),
    ("Extract all parties and their roles", "structured_extraction"),
    ("Which documents mention a liability cap?", "multi_document_qa"),
])
def test_keyword_fast_path_skips_llm(supervisor, query, intent):
    assert supervisor.classify(query).intent == intent


def test_selected_document_defaults_to_single_doc_qa(supervisor):
    result = supervisor.classify("What is the notice period?", doc_id="doc-1")
    assert result.intent == "single_document_qa"
    assert result.target_doc_id == "doc-1"


def test_llm_fallback_rejects_unknown_intent():
    llm = MagicMock()
    llm.generate_json.return_value = {"intent": "made_up", "confidence": 0.9}
    result = SupervisorAgent(llm=llm).classify("What is the notice period?")
    assert result.intent == "multi_document_qa"


def test_llm_failure_falls_back_to_default():
    llm = MagicMock()
    llm.generate_json.side_effect = RuntimeError("ollama down")
    result = SupervisorAgent(llm=llm).classify("What is the notice period?")
    assert result.intent == "multi_document_qa"
    assert result.confidence == 0.5
