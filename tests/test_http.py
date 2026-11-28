import pytest
import responses

from foresight.ingestion.http import RateLimitedSession


def test_requires_user_agent():
    with pytest.raises(ValueError):
        RateLimitedSession("  ")


@responses.activate
def test_sends_user_agent_and_raises_on_404():
    responses.get("https://example.test/ok", json={"a": 1})
    responses.get("https://example.test/missing", status=404)
    s = RateLimitedSession("test-agent contact@example.test", max_per_second=1000)

    assert s.get("https://example.test/ok").json() == {"a": 1}
    assert responses.calls[0].request.headers["User-Agent"] == "test-agent contact@example.test"
    with pytest.raises(Exception):  # noqa: B017
        s.get("https://example.test/missing")


@responses.activate
def test_download_is_atomic(tmp_path):
    body = b"x" * 5000
    responses.get("https://example.test/file.zip", body=body)
    s = RateLimitedSession("agent", max_per_second=1000)
    dest = tmp_path / "sub" / "file.zip"
    s.download("https://example.test/file.zip", dest, chunk_size=1000)
    assert dest.read_bytes() == body
    assert not (tmp_path / "sub" / "file.zip.part").exists()
