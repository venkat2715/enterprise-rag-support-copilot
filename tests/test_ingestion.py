from tests.conftest import ADMIN, VIEWER


def test_json_ingest_creates_chunks(client):
    response = client.post(
        "/documents",
        headers=ADMIN,
        json={
            "title": "VPN Setup Guide",
            "content": (
                "Install the VPN client from the IT portal.\n\n"
                "Sign in with your company email and approve the MFA prompt "
                "to connect to the office network."
            ),
            "source": "test",
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "VPN Setup Guide"
    assert body["chunk_count"] >= 1

    listed = client.get("/documents", headers=VIEWER)
    assert listed.status_code == 200
    assert any(d["document_id"] == body["document_id"] for d in listed.json())


def test_markdown_upload_ingest(client):
    response = client.post(
        "/documents/upload",
        headers=ADMIN,
        files={
            "file": (
                "onboarding-checklist.md",
                b"# Onboarding\n\nCollect your laptop from IT on day one.",
                "text/markdown",
            )
        },
    )
    assert response.status_code == 201
    assert response.json()["title"] == "Onboarding Checklist"


def test_upload_rejects_unsupported_type(client):
    response = client.post(
        "/documents/upload",
        headers=ADMIN,
        files={"file": ("evil.exe", b"MZ...", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_long_document_is_chunked(client):
    content = "\n\n".join(f"Paragraph {i}. " + "detail " * 60 for i in range(6))
    response = client.post(
        "/documents",
        headers=ADMIN,
        json={"title": "Long Doc", "content": content},
    )
    assert response.status_code == 201
    assert response.json()["chunk_count"] > 1


def test_delete_document(client):
    created = client.post(
        "/documents",
        headers=ADMIN,
        json={"title": "Temp", "content": "Temporary content to delete."},
    ).json()
    deleted = client.delete(f"/documents/{created['document_id']}", headers=ADMIN)
    assert deleted.status_code == 204
    assert client.delete(
        f"/documents/{created['document_id']}", headers=ADMIN
    ).status_code == 404
