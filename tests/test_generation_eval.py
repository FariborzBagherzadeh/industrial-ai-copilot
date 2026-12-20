import pytest

from industrial_ai_copilot.evaluation.generation_judge import (
    ClaimJudgment,
    FactJudgment,
    JudgeReview,
    score_review,
)


def test_perfect_answer():
    review = JudgeReview(
        facts=[
            FactJudgment(index=0, covered=True),
            FactJudgment(index=1, covered=True),
        ],
        claims=[
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=True,
            ),
        ],
    )

    scores = score_review(
        review,
        fact_count=2,
        claim_count=1,
    )

    assert scores["reference_fact_coverage"] == 1.0
    assert scores["faithfulness"] == 1.0
    assert scores["answer_relevance"] == 1.0
    assert scores["strict_pass"] is True


def test_partial_reference_coverage():
    review = JudgeReview(
        facts=[
            FactJudgment(index=0, covered=True),
            FactJudgment(index=1, covered=False),
        ],
        claims=[
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=True,
            ),
        ],
    )

    scores = score_review(
        review,
        fact_count=2,
        claim_count=1,
    )

    assert scores["reference_fact_coverage"] == 0.5
    assert scores["strict_pass"] is False


def test_unsupported_claim():
    review = JudgeReview(
        facts=[
            FactJudgment(index=0, covered=True),
        ],
        claims=[
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=True,
            ),
            ClaimJudgment(
                index=1,
                supported=False,
                relevant=True,
            ),
        ],
    )

    scores = score_review(
        review,
        fact_count=1,
        claim_count=2,
    )

    assert scores["faithfulness"] == 0.5
    assert scores["strict_pass"] is False


def test_irrelevant_claim():
    review = JudgeReview(
        facts=[
            FactJudgment(index=0, covered=True),
        ],
        claims=[
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=False,
            ),
        ],
    )

    scores = score_review(
        review,
        fact_count=1,
        claim_count=1,
    )

    assert scores["answer_relevance"] == 0.0
    assert scores["strict_pass"] is False


def test_missing_fact_judgment():
    review = JudgeReview(
        facts=[
            FactJudgment(index=0, covered=True),
        ],
        claims=[
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=True,
            ),
        ],
    )

    with pytest.raises(ValueError):
        score_review(
            review,
            fact_count=2,
            claim_count=1,
        )


def test_duplicate_claim_judgments():
    review = JudgeReview(
        facts=[
            FactJudgment(index=0, covered=True),
        ],
        claims=[
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=True,
            ),
            ClaimJudgment(
                index=0,
                supported=True,
                relevant=True,
            ),
        ],
    )

    with pytest.raises(ValueError):
        score_review(
            review,
            fact_count=1,
            claim_count=2,
        )


def test_invalid_fact_count():
    review = JudgeReview(
        facts=[],
        claims=[],
    )

    with pytest.raises(ValueError):
        score_review(
            review,
            fact_count=0,
            claim_count=1,
        )
