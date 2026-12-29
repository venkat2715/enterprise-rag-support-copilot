from tests.conftest import VIEWER


def test_search_returns_relevant_chunk_with_scores(client):
    response = client.post(
        "/search",
        headers=VIEWER,
        json={"query": "How do I reset my password?", "top_k": 3},
    )
    assert response.status_code == 200
    hits = response.json()
    assert hits, "expected at least one hit"
    assert hits[0]["title"] == "Password Reset"
    for key in ("keyword_score", "semantic_score", "fused_score"):
        assert 0.0 <= hits[0][key] <= 1.0


def test_answer_includes_citations(client):
    response = client.post(
        "/answer",
        headers=VIEWER,
        json={"query": "How do I request a refund for an invoice charge?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["confidence"] > 0
    assert body["citations"], "answer must cite source chunks"
    assert body["citations"][0]["title"] == "Billing And Refunds"
    assert body["citations"][0]["chunk_id"]
    assert "refund" in body["answer"].lower()


def test_low_confidence_refusal(client):
    response = client.post(
        "/answer",
        headers=VIEWER,
        json={"query": "What is the airspeed velocity of an unladen swallow?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert "I don't know" in body["answer"]
    assert body["citations"] == []
