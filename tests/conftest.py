import os

import pytest

from raf_adk.memory.postgres import PostgresMemory


@pytest.fixture
async def memory():
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL is not set")
    store = PostgresMemory(url)
    await store.setup()
    try:
        yield store
    finally:
        await store.close()
