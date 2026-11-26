from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from types import SimpleNamespace

import pytest
import requests

from scripts.register_model import _find_digest_version, _retry_connection


class _DisconnectingHandler(BaseHTTPRequestHandler):
    requests_seen = 0
    disconnects = 0

    def do_GET(self) -> None:
        type(self).requests_seen += 1
        if type(self).requests_seen <= type(self).disconnects:
            self.connection.shutdown(2)
            self.connection.close()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ready")

    def log_message(self, format: str, *args: object) -> None:
        return


def _serve(disconnects: int) -> tuple[ThreadingHTTPServer, threading.Thread]:
    _DisconnectingHandler.requests_seen = 0
    _DisconnectingHandler.disconnects = disconnects
    server = ThreadingHTTPServer(("127.0.0.1", 0), _DisconnectingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_retry_survives_server_closing_connection_then_returns_response() -> None:
    server, thread = _serve(disconnects=2)
    delays = []
    try:
        response = _retry_connection(
            lambda: requests.get(
                f"http://127.0.0.1:{server.server_port}/health",
                timeout=1,
            ),
            sleep=delays.append,
        )

        assert response.text == "ready"
        assert _DisconnectingHandler.requests_seen == 3
        assert delays == [1.0, 2.0]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_digest_match_reuses_existing_registry_version() -> None:
    older = SimpleNamespace(version="1", tags={"model_sha256": "old"})
    existing = SimpleNamespace(version="2", tags={"model_sha256": "current"})

    assert _find_digest_version([older, existing], "current") is existing
    assert _find_digest_version([older], "current") is None


def test_retry_uses_five_attempts_when_server_always_closes_connection() -> None:
    server, thread = _serve(disconnects=5)
    try:
        with pytest.raises(requests.exceptions.ConnectionError):
            _retry_connection(
                lambda: requests.get(
                    f"http://127.0.0.1:{server.server_port}/health",
                    timeout=1,
                ),
                sleep=lambda _: None,
            )

        assert _DisconnectingHandler.requests_seen == 5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
