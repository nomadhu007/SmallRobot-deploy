"""Persistent HTTPS connection to DashScope, shared by LLM and TTS.

Measured on this board: identical streaming request, first token at 0.92 s on
a fresh connection versus 0.34 s when the connection is reused. The 0.58 s
difference is pure TCP+TLS handshake, and it is paid on *every* turn if you
use urllib. That is the same reason the reference design keeps an MQTT session
open instead of reconnecting per utterance.

A keepalive pinger holds the connection open through idle periods so the first
thing a user says after a pause is not the one that pays for the handshake.
"""
from __future__ import annotations

import http.client
import json
import logging
import ssl
import threading
import time
from typing import Iterator, Optional

logger = logging.getLogger("voice.http")

HOST = "dashscope.aliyuncs.com"
IDLE_REFRESH = 240.0        # re-handshake if unused this long (server may drop us)


class HttpError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__("HTTP %d: %s" % (status, body[:200]))
        self.status = status
        self.body = body


class DashScopeClient:
    """Thread-safe-ish persistent client. One request in flight at a time.

    LLM and TTS each hold their own instance: their streams overlap in the
    pipeline, and a single HTTP/1.1 connection cannot interleave two responses.
    """

    def __init__(self, api_key: str, timeout: float = 60.0, name: str = "ds",
                 host: str = HOST):
        self.api_key = api_key
        self.timeout = timeout
        self.name = name
        # host 可换：同一套连接复用/保活逻辑也给 OpenAI 用，
        # 免得为第二家供应商再写一遍握手管理。
        self.host = host
        self._conn: Optional[http.client.HTTPSConnection] = None
        self._last_used = 0.0
        self._lock = threading.Lock()
        self._ctx = ssl.create_default_context()

    # ---------------------------------------------------------------- conn
    def _fresh(self) -> http.client.HTTPSConnection:
        conn = http.client.HTTPSConnection(self.host, timeout=self.timeout,
                                           context=self._ctx)
        conn.connect()
        logger.debug("%s: new connection to %s", self.name, self.host)
        return conn

    def _get_conn(self) -> http.client.HTTPSConnection:
        now = time.time()
        if self._conn is not None and now - self._last_used > IDLE_REFRESH:
            self._close()
        if self._conn is None:
            self._conn = self._fresh()
        return self._conn

    def _close(self) -> None:
        c, self._conn = self._conn, None
        if c is not None:
            try:
                c.close()
            except Exception:
                pass

    def warmup(self) -> float:
        """Open the connection ahead of time. Returns seconds spent."""
        t0 = time.time()
        with self._lock:
            try:
                self._close()
                self._conn = self._fresh()
                self._last_used = time.time()
            except Exception as e:
                logger.warning("%s: warmup failed: %s", self.name, e)
                return -1.0
        return time.time() - t0

    def close(self) -> None:
        with self._lock:
            self._close()

    # ------------------------------------------------------------- request
    def stream_sse(self, path: str, body: dict,
                   extra_headers: Optional[dict] = None) -> Iterator[dict]:
        """POST and yield parsed SSE `data:` events.

        Retries once on a dropped connection, which is the normal way a
        long-idle keep-alive dies; a second failure is surfaced.
        """
        payload = json.dumps(body).encode()
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        if extra_headers:
            headers.update(extra_headers)

        with self._lock:
            for attempt in (1, 2):
                try:
                    conn = self._get_conn()
                    conn.request("POST", path, payload, headers)
                    resp = conn.getresponse()
                    if resp.status >= 400:
                        text = resp.read().decode("utf-8", "replace")
                        self._close()          # error bodies leave the stream dirty
                        raise HttpError(resp.status, text)
                    break
                except HttpError:
                    raise
                except Exception as e:
                    self._close()
                    if attempt == 2:
                        raise RuntimeError("%s: 请求失败: %s" % (self.name, e)) from e
                    logger.debug("%s: connection died (%s), retrying", self.name, e)

            try:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if not chunk or chunk == "[DONE]":
                        continue
                    try:
                        yield json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
            finally:
                self._last_used = time.time()
                # Iterating the response to completion *is* the drain for a
                # chunked SSE body. Do NOT call resp.read() here as a
                # belt-and-braces drain: with keep-alive the server sends
                # nothing more, so that read blocks until the socket timeout
                # (observed: a 2 s synthesis turning into 8.6 s, and the next
                # one failing outright with "read operation timed out").
                if not resp.isclosed():
                    # Stopped early (abort/exception): the stream is mid-body,
                    # so the connection can't be reused. Drop it.
                    self._close()

    def post_json(self, path: str, body: dict) -> dict:
        payload = json.dumps(body).encode()
        headers = {"Authorization": "Bearer " + self.api_key,
                   "Content-Type": "application/json",
                   "Connection": "keep-alive"}
        with self._lock:
            for attempt in (1, 2):
                try:
                    conn = self._get_conn()
                    conn.request("POST", path, payload, headers)
                    resp = conn.getresponse()
                    text = resp.read().decode("utf-8", "replace")
                    self._last_used = time.time()
                    if resp.status >= 400:
                        self._close()
                        raise HttpError(resp.status, text)
                    return json.loads(text)
                except HttpError:
                    raise
                except Exception as e:
                    self._close()
                    if attempt == 2:
                        raise RuntimeError("%s: 请求失败: %s" % (self.name, e)) from e
        raise RuntimeError("unreachable")


class KeepAlive:
    """Periodically touches a client so the socket does not go cold.

    Without this, the first utterance after a few minutes of silence pays the
    full handshake again - exactly the case where a person expects the lamp to
    answer instantly.
    """

    def __init__(self, clients: list, interval: float = 150.0):
        self.clients = clients
        self.interval = interval
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._th:
            return
        self._th = threading.Thread(target=self._run, name="keepalive", daemon=True)
        self._th.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            for c in self.clients:
                try:
                    c.warmup()
                except Exception:
                    logger.debug("keepalive: %s warmup failed", getattr(c, "name", "?"))

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=3)
            self._th = None
