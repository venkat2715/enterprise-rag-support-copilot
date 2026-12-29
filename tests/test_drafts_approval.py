from tests.conftest import ADMIN, AGENT, VIEWER


def _create_draft(client):
    response = client.post(
        "/drafts",
        headers=AGENT,
        json={
            "subject": "Forgot password",
            "body": "I forgot my password and cannot sign in. How do I reset it?",
        },
    )
    assert response.status_code == 201
    return response.json()


def test_draft_is_grounded_and_pending(client):
    draft = _create_draft(client)
    assert draft["status"] == "pending"
    assert draft["category"] == "account_access"
    assert draft["citations"], "draft should cite retrieved docs"
    assert draft["citations"][0]["title"] == "Password Reset"
    assert "password" in draft["reply_text"].lower()


def test_approve_flow_with_edit(client):
    draft = _create_draft(client)
    approved = client.post(
        f"/drafts/{draft['draft_id']}/approve",
        headers=ADMIN,
        json={"note": "Looks good", "edited_text": "Edited final reply."},
    )
    assert approved.status_code == 200
    body = approved.json()
    assert body["status"] == "approved"
    assert body["reply_text"] == "Edited final reply."
    assert body["decided_at"] is not None

    # A decided draft cannot be decided again.
    again = client.post(
        f"/drafts/{draft['draft_id']}/approve", headers=ADMIN, json={}
    )
    assert again.status_code == 409


def test_reject_flow(client):
    draft = _create_draft(client)
    rejected = client.post(
        f"/drafts/{draft['draft_id']}/reject",
        headers=ADMIN,
        json={"note": "Tone needs work"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert rejected.json()["decision_note"] == "Tone needs work"


def test_agent_cannot_approve_and_viewer_cannot_draft(client):
    draft = _create_draft(client)
    assert client.post(
        f"/drafts/{draft['draft_id']}/approve", headers=AGENT, json={}
    ).status_code == 403
    assert client.post(
        "/drafts",
        headers=VIEWER,
        json={"subject": "Hi", "body": "Help me"},
    ).status_code == 403


def test_unknown_draft_404(client):
    assert client.get("/drafts/nope", headers=AGENT).status_code == 404
    assert client.post(
        "/drafts/nope/approve", headers=ADMIN, json={}
    ).status_code == 404
