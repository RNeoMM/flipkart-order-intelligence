import asyncio
import math
import time
from collections import Counter
from threading import Lock

from starlette.responses import JSONResponse


class ApiProtectionMiddleware:
    def __init__(self, app, window_seconds=60, per_client=120,
                 global_limit=300, chat_per_client=20, chat_global=60,
                 json_bytes=64 * 1024, upload_bytes=6 * 1024 * 1024,
                 max_inflight=4, body_timeout=15):
        self.app = app
        self.window_seconds = window_seconds
        self.per_client = per_client
        self.global_limit = global_limit
        self.chat_per_client = chat_per_client
        self.chat_global = chat_global
        self.json_bytes = json_bytes
        self.upload_bytes = upload_bytes
        self.max_inflight = max_inflight
        self.body_timeout = body_timeout
        self.lock = Lock()
        self.window = None
        self.counts = Counter()
        self.chat_counts = Counter()
        self.total = 0
        self.chat_total = 0
        self.active = 0

    def admit(self, client, chat, costly):
        now = time.monotonic()
        window = int(now // self.window_seconds)
        retry = max(1, math.ceil((window + 1) * self.window_seconds - now))
        with self.lock:
            if window != self.window:
                self.window = window
                self.counts.clear()
                self.chat_counts.clear()
                self.total = 0
                self.chat_total = 0
            if (self.total >= self.global_limit or
                    self.counts[client] >= self.per_client or
                    (chat and (self.chat_total >= self.chat_global or
                               self.chat_counts[client] >= self.chat_per_client))):
                return 429, retry
            self.total += 1
            self.counts[client] += 1
            if chat:
                self.chat_total += 1
                self.chat_counts[client] += 1
            if costly:
                if self.active >= self.max_inflight:
                    return 503, 2
                self.active += 1
            return 0, 0

    async def reject(self, scope, receive, send, status, detail, retry=None):
        headers = {"Cache-Control": "no-store"}
        if retry is not None:
            headers["Retry-After"] = str(retry)
        await JSONResponse({"detail": detail}, status_code=status,
                           headers=headers)(scope, receive, send)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "").rstrip("/")
        method = scope.get("method", "GET").upper()
        if not path.startswith("/api/") or method == "OPTIONS":
            return await self.app(scope, receive, send)
        costly = method in {"POST", "PUT", "PATCH", "DELETE"}
        chat = path == "/api/chat"
        client = (scope.get("client") or ("unknown", 0))[0]
        status, retry = self.admit(client, chat, costly)
        if status:
            detail = "Too many requests. Please try again later." if status == 429 else "Server busy. Please retry shortly."
            return await self.reject(scope, receive, send, status, detail, retry)
        try:
            if not costly:
                return await self.app(scope, receive, send)
            limit = self.upload_bytes if path in {"/api/classify-image", "/api/classify-fashion"} else self.json_bytes
            lengths = [v for k, v in scope.get("headers", []) if k.lower() == b"content-length"]
            if lengths:
                if len(lengths) != 1 or not lengths[0].isdigit():
                    return await self.reject(scope, receive, send, 400, "Invalid Content-Length.")
                try:
                    declared = int(lengths[0])
                except ValueError:
                    return await self.reject(scope, receive, send, 400, "Invalid Content-Length.")
                if declared > limit:
                    return await self.reject(scope, receive, send, 413, "Request body too large.")
            body = bytearray()
            try:
                async with asyncio.timeout(self.body_timeout):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        if message["type"] != "http.request":
                            continue
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > limit:
                            return await self.reject(scope, receive, send, 413, "Request body too large.")
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                return await self.reject(scope, receive, send, 408, "Request body timed out.")
            replayed = False

            async def replay():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            return await self.app(scope, replay, send)
        finally:
            if costly:
                with self.lock:
                    self.active -= 1
