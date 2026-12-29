from app.triage import classify_ticket
from tests.conftest import AGENT


def test_billing_classification(client):
    response = client.post(
        "/tickets/classify",
        headers=AGENT,
        json={
            "subject": "Wrong invoice charge",
            "body": "We were charged twice on this invoice and need a refund.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "billing"
    assert body["reasons"]
    assert "rule-based" in body["method"]


def test_critical_outage_escalates():
    result = classify_ticket(
        "Production down",
        "Complete outage: all users cannot login, service down since 9am.",
    )
    assert result.priority == "critical"
    assert result.escalate is True


def test_escalation_signals_detected():
    result = classify_ticket(
        "Still broken",
        "This is the third time. It is unacceptable and we will cancel our "
        "contract and involve legal if not fixed.",
    )
    assert result.escalate is True


def test_feature_request_low_priority():
    result = classify_ticket(
        "Feature request",
        "No rush, minor suggestion: please add dark mode when you get a chance.",
    )
    assert result.category == "feature_request"
    assert result.priority == "low"
    assert result.escalate is False


def test_general_fallback():
    result = classify_ticket("Hello", "Just saying thanks for the webinar.")
    assert result.category == "general"
    assert result.priority == "normal"
