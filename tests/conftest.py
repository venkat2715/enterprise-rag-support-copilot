import pytest
from fastapi.testclient import TestClient

from app.main import app, load_sample_docs, store

ADMIN = {"X-API-Key": "admin-demo-key"}
AGENT = {"X-API-Key": "agent-demo-key"}
VIEWER = {"X-API-Key": "viewer-demo-key"}


@pytest.fixture()
def client() -> TestClient:
    """Fresh store pre-loaded with the bundled sample docs per test."""
    store.reset()
    load_sample_docs()
    with TestClient(app) as test_client:
        yield test_client
    store.reset()
