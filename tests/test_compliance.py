from unittest.mock import MagicMock

from backend.agents.compliance import ComplianceAgent


def test_missing_required_gdpr_clauses_are_non_compliant(context_factory):
    llm = MagicMock()
    llm.generate_json.side_effect = AssertionError("no keywords, so no LLM call")
    llm.generate.return_value = "summary"
    ctx = context_factory("This agreement covers the delivery of office furniture.")
    report = ComplianceAgent(llm=llm).check(ctx, framework="gdpr")
    assert report.overall_status == "non_compliant"
    assert report.non_compliant_count >= 1
    assert {f.rule_id for f in report.findings} >= {"GDPR-6", "GDPR-28"}
