import re

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize("asset_name", ["chat.css", "chat.js"])
def test_chat_page_uses_versioned_asset_urls(asset_name):
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert re.search(rf'/static/{re.escape(asset_name)}\?v=\d+"', response.text)


@pytest.mark.parametrize("asset_name", ["chat.css", "chat.js"])
def test_chat_assets_require_cache_revalidation(asset_name):
    client = TestClient(app)
    path = f"/static/{asset_name}"
    asset = client.get(path)

    assert asset.status_code == 200
    assert asset.headers.get("cache-control") == "no-cache"

    cached = client.get(path, headers={"If-None-Match": asset.headers["etag"]})

    assert cached.status_code == 304
    assert cached.headers.get("cache-control") == "no-cache"
