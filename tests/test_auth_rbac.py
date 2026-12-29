from tests.conftest import ADMIN, AGENT, VIEWER


def test_health_is_public(client):
    assert client.get("/health").status_code == 200


def test_missing_and_invalid_keys_rejected(client):
    assert client.get("/documents").status_code == 401
    assert client.get(
        "/documents", headers={"X-API-Key": "not-a-real-key"}
    ).status_code == 401


def test_viewer_can_query_but_not_ingest_or_classify(client):
    assert client.post(
        "/answer", headers=VIEWER, json={"query": "reset password"}
    ).status_code == 200
    assert client.post(
        "/documents",
        headers=VIEWER,
        json={"title": "Nope", "content": "Viewer must not ingest."},
    ).status_code == 403
    assert client.post(
        "/tickets/classify",
        headers=VIEWER,
        json={"subject": "Invoice", "body": "Refund please"},
    ).status_code == 403


def test_agent_can_classify_but_not_ingest(client):
    assert client.post(
        "/tickets/classify",
        headers=AGENT,
        json={"subject": "Invoice", "body": "Refund please"},
    ).status_code == 200
    assert client.post(
        "/documents",
        headers=AGENT,
        json={"title": "Nope", "content": "Agent must not ingest."},
    ).status_code == 403


def test_admin_has_full_access(client):
    assert client.post(
        "/documents",
        headers=ADMIN,
        json={"title": "Admin Doc", "content": "Admins can ingest documents."},
    ).status_code == 201
