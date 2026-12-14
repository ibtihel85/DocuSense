from evaluation.metrics import faithfulness_score


def test_grounded_answer_scores_high():
    ctx = ["Either party may terminate this agreement with thirty days written notice."]
    answer = "Either party may terminate the agreement with thirty days written notice."
    assert faithfulness_score(answer, ctx) > 0.8


def test_unrelated_answer_scores_low():
    ctx = ["Either party may terminate this agreement with thirty days written notice."]
    answer = "The supplier guarantees delivery of furniture within fourteen business days."
    assert faithfulness_score(answer, ctx) < 0.3


def test_empty_inputs_score_zero():
    assert faithfulness_score("", ["x"]) == 0.0
    assert faithfulness_score("Some answer here that is long enough.", []) == 0.0
