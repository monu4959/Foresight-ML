"""HTTP session with polite rate limiting, retries and streaming downloads."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

RETRY_STATUS = (429, 500, 502, 503, 504)


class RateLimitedSession:
    """A `requests` session that never exceeds `max_per_second` requests.

    SEC EDGAR allows at most 10 requests/second per client and blocks clients
    that exceed it, so every outbound request goes through a simple throttle.
    """

    def __init__(
        self,
        user_agent: str,
        max_per_second: float = 8.0,
        total_retries: int = 5,
        backoff_factor: float = 1.0,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("A non-empty User-Agent is required (SEC fair-access policy).")
        self._min_interval = 1.0 / max_per_second
        self._last_request = 0.0
        self._lock = threading.Lock()

        retry = Retry(
            total=total_retries,
            backoff_factor=backoff_factor,
            status_forcelist=RETRY_STATUS,
            allowed_methods=("GET", "HEAD"),
            respect_retry_after_header=True,
        )
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))

    def _throttle(self) -> None:
        with self._lock:
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def get(self, url: str, **kwargs: object) -> requests.Response:
        """Throttled GET that raises on HTTP errors."""
        self._throttle()
        kwargs.setdefault("timeout", 60)
        response = self.session.get(url, **kwargs)  # type: ignore[arg-type]
        response.raise_for_status()
        return response

    def download(self, url: str, dest: Path, chunk_size: int = 1 << 20) -> Path:
        """Stream `url` to `dest` atomically (via a `.part` file)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        response = self.get(url, stream=True, timeout=300)
        total = int(response.headers.get("Content-Length", 0))
        written = 0
        last_log = 0.0
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=chunk_size):
                fh.write(chunk)
                written += len(chunk)
                if time.monotonic() - last_log > 10:
                    pct = f" ({written / total:.0%})" if total else ""
                    logger.info("Downloading %s: %.0f MB%s", dest.name, written / 1e6, pct)
                    last_log = time.monotonic()
        if total and written != total:
            tmp.unlink(missing_ok=True)
            raise OSError(f"Incomplete download of {url}: {written} of {total} bytes")
        tmp.replace(dest)
        logger.info("Saved %s (%.0f MB)", dest, written / 1e6)
        return dest
