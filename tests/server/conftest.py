from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", max_worlds=16, stream_ring=256, client_queue=32)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c
