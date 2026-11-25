from __future__ import annotations

import pytest

from app.config import Settings
from app.db import Database


@pytest.fixture
def settings(tmp_path) -> Settings:
    database_path = (tmp_path / "test.db").as_posix()
    return Settings(
        groq_api_key="test-key",
        database_url=f"sqlite:///{database_path}",
        max_retries=0,
        retry_base_delay_seconds=0.0,
        cache_ttl_seconds=60.0,
        cache_max_entries=32,
    )


@pytest.fixture
def database(settings: Settings) -> Database:
    db = Database(settings.database_url)
    db.init()
    yield db
    db.dispose()
