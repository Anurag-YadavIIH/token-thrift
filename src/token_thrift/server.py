"""A local address that speaks the OpenAI chat format, so an existing app needs no new code.

Point the app's base URL at it and use the name of a route as the model name. Only programs on this
computer can reach it, and requests from web pages are refused, because each one could cost money.
"""

from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from token_thrift.ledger import BudgetExceeded
from token_thrift.router import NoAnswer, Thrift

MAX_BODY = 20_000_000


def make_server(thrift: Thrift, port: int = 8484) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _reply(self, status: int, data: dict, headers: dict[str, str] | None = None) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            if status >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._reply(status, {"error": {"message": message, "type": "token_thrift"}})

        def _allowed(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in ("127.0.0.1", "localhost") and not self.headers.get("Origin"):
                return True
            self._error(403, "only programs on this computer may use this address")
            return False

        def do_GET(self) -> None:
            if not self._allowed():
                return
            if self.path == "/v1/models":
                routes = [{"id": r, "object": "model"} for r in thrift.config.routes]
                self._reply(200, {"object": "list", "data": routes})
            elif self.path == "/report":
                self._reply(200, thrift.ledger.summary())
            else:
                self._error(404, "not found")

        def do_POST(self) -> None:
            if not self._allowed():
                return
            if self.path != "/v1/chat/completions":
                return self._error(404, "not found")
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._error(415, "send application/json")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                task, messages = body.pop("model"), body.pop("messages")
                if not (
                    isinstance(messages, list) and all(isinstance(m, dict) and "role" in m for m in messages)
                ):
                    raise ValueError
            except (ValueError, KeyError, AttributeError, TypeError):
                return self._error(400, "send a JSON object with model and messages")
            if task not in thrift.config.routes:
                return self._error(404, f"no route '{task}'. Routes: {', '.join(thrift.config.routes)}")
            if body.pop("stream", False) or body.get("n", 1) != 1:
                return self._error(
                    400, "streaming and n > 1 are not supported, because answers are checked first"
                )
            body.pop("stream_options", None)
            try:
                r = thrift.ask(task, messages, **body)
            except BudgetExceeded as e:
                return self._error(402, str(e))
            except NoAnswer as e:
                return self._error(502, str(e))
            except Exception as e:  # the app must get an answer, not a dropped connection
                return self._error(500, f"internal error: {type(e).__name__}")
            data = {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": r.model,
                "choices": [{"index": 0, "message": r.message, "finish_reason": r.finish}],
                "usage": {
                    "prompt_tokens": r.usage.input,
                    "completion_tokens": r.usage.output,
                    "total_tokens": r.usage.input + r.usage.output,
                },
            }
            info = {
                "X-Thrift-Source": r.source,
                "X-Thrift-Cost": f"{r.cost:.6f}",
                "X-Thrift-Baseline": f"{r.baseline:.6f}",
                "X-Thrift-Passed": str(r.ok).lower(),
            }
            self._reply(200, data, info)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
