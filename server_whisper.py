#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Dependency OpenAI-Compatible HTTP Server for Whisper-Large-v3 Cuckoo.

Implements drop-in endpoints compatible with the OpenAI Python SDK and curl:
  - GET  /health
  - GET  /v1/models
  - POST /v1/audio/transcriptions  (response_format: json | text | srt | vtt | verbose_json)
  - POST /v1/audio/translations    (task=translate)

Example:
  python3 server_whisper.py --sph whisper_large_v3_cuckoo.sph --port 8000 --vad auto
  curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \\
       -F file=@sample.mp3 -F model=whisper-large-v3-cuckoo
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy_default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from engine.vad import format_srt, format_vtt, transcribe_with_vad
from run_whisper import load_whisper, normalize_language

MODEL_IDS = ("whisper-large-v3-cuckoo", "whisper-1")


def parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data cleanly using Python stdlib email.parser (no cgi dependency)."""
    if "multipart/form-data" not in (content_type or "").lower():
        raise ValueError("Content-Type must be multipart/form-data")
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_policy_default).parsebytes(header_bytes + body)
    if not msg.is_multipart():
        raise ValueError("Malformed multipart/form-data payload")

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[str(name)] = (str(filename), payload)
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace").strip()
    return fields, files


def _safe_suffix(filename: str) -> str:
    ext = Path(filename or "audio.wav").suffix.lower()
    if re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
        return ext
    return ".wav"


class WhisperHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding the loaded Whisper engine and concurrency lock."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        model: Any,
        backend_name: str = "auto",
        default_vad: str = "off",
        api_key: str | None = None,
        max_upload_bytes: int = 100 * 1024 * 1024,
        max_tokens: int = 224,
    ) -> None:
        super().__init__(server_address, WhisperRequestHandler)
        self.model = model
        self.backend_name = backend_name
        self.default_vad = default_vad
        self.api_key = api_key
        self.max_upload_bytes = max_upload_bytes
        self.max_tokens = max_tokens
        self.infer_lock = threading.Lock()
        self.started_at = int(time.time())


class WhisperRequestHandler(BaseHTTPRequestHandler):
    server: WhisperHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Clean concise stdout access line without leaking auth headers
        print(f"[HTTP] {self.address_string()} {format % args}", flush=True)

    def _send_bytes(self, status: int, data: bytes, content_type: str, *, close_conn: bool = False) -> None:
        if close_conn:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if close_conn:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _send_json(self, status: int, obj: Any, *, close_conn: bool = False) -> None:
        self._send_bytes(
            status,
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            close_conn=close_conn,
        )

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error", *, drain_post: bool = False) -> None:
        if drain_post:
            try:
                rem = min(int(self.headers.get("Content-Length", "0")), 16 * 1024 * 1024)
                while rem > 0:
                    chunk = self.rfile.read(min(65536, rem))
                    if not chunk:
                        break
                    rem -= len(chunk)
            except Exception:
                pass
        self._send_json(status, {"error": {"message": message, "type": err_type}}, close_conn=drain_post)

    def _check_auth(self, *, is_post: bool = False) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {expected}":
            return True
        self._send_error_json(HTTPStatus.UNAUTHORIZED, "Invalid API key", "authentication_error", drain_post=is_post)
        return False

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/health"):
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": MODEL_IDS[0],
                    "backend": self.server.backend_name,
                    "default_vad": self.server.default_vad,
                },
            )
            return
        if path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {"id": mid, "object": "model", "created": self.server.started_at, "owned_by": "cuckoo"}
                        for mid in MODEL_IDS
                    ],
                },
            )
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/audio/transcriptions", "/v1/audio/translations"):
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", drain_post=True)
            return
        if not self._check_auth(is_post=True):
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header", drain_post=True)
            return
        if content_len <= 0:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Empty request body")
            return
        if content_len > self.server.max_upload_bytes:
            self._send_error_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Upload exceeds limit of {max(1, self.server.max_upload_bytes // (1024 * 1024))} MB",
                drain_post=True,
            )
            return

        body = self.rfile.read(content_len)
        if len(body) < content_len:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Incomplete request body")
            return
        try:
            fields, files = parse_multipart_form(self.headers.get("Content-Type", ""), body)
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        if "file" not in files:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required multipart field 'file'")
            return

        filename, raw_audio = files["file"]
        if not raw_audio:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Uploaded audio file is empty")
            return

        task = "translate" if path.endswith("/translations") else "transcribe"
        lang_raw = (fields.get("language") or "auto").strip() or "auto"
        try:
            lang_norm = normalize_language(lang_raw)
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        lang = lang_norm if lang_norm is not None else "auto"
        resp_fmt = (fields.get("response_format") or "json").strip().lower()
        if resp_fmt not in ("json", "text", "srt", "vtt", "verbose_json"):
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Unsupported response_format: {resp_fmt}")
            return
        vad_mode = (fields.get("vad") or self.server.default_vad).strip().lower()
        if vad_mode not in ("off", "auto", "energy", "silero"):
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Unsupported vad mode: {vad_mode}")
            return
        use_pi0 = (fields.get("no_pi0", "").lower() not in ("1", "true", "yes"))

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix="cuckoo_api_", suffix=_safe_suffix(filename), delete=False) as tf:
                tf.write(raw_audio)
                tmp_path = Path(tf.name)

            with self.server.infer_lock:
                res = transcribe_with_vad(
                    self.server.model,
                    tmp_path,
                    vad_mode=vad_mode,
                    language=lang,
                    task=task,
                    pi0=use_pi0,
                    max_tok=self.server.max_tokens,
                )
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid input: {exc}")
            return
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
            return
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

        text = str(res.get("text", "")).strip()
        segs = res.get("segments") or []
        if not segs and text:
            segs = [{"start": 0.0, "end": float(res.get("duration_s", 0.0)), "text": text}]

        if resp_fmt == "text":
            self._send_bytes(HTTPStatus.OK, (text + "\n").encode("utf-8"), "text/plain; charset=utf-8")
            return
        if resp_fmt == "srt":
            self._send_bytes(HTTPStatus.OK, format_srt(segs).encode("utf-8"), "text/plain; charset=utf-8")
            return
        if resp_fmt == "vtt":
            self._send_bytes(HTTPStatus.OK, format_vtt(segs).encode("utf-8"), "text/vtt; charset=utf-8")
            return
        if resp_fmt == "verbose_json":
            self._send_json(
                HTTPStatus.OK,
                {
                    "task": task,
                    "language": res.get("language") or "en",
                    "duration": float(res.get("duration_s", 0.0)),
                    "text": text,
                    "segments": [
                        {
                            "id": i,
                            "start": float(s.get("start", 0.0)),
                            "end": float(s.get("end", 0.0)),
                            "text": str(s.get("text", "")),
                        }
                        for i, s in enumerate(segs)
                    ],
                    "vad_mode": res.get("vad_mode", vad_mode),
                },
            )
            return
        self._send_json(HTTPStatus.OK, {"text": text})


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP API server for Whisper-Large-v3 Cuckoo")
    ap.add_argument("--sph", default=None, help="Path to whisper_large_v3_cuckoo.sph")
    ap.add_argument("--backend", choices=["auto", "metal", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", "-t", type=int, default=0, help="CPU worker threads (0 = auto)")
    ap.add_argument("--lib-path", default=None, help="Optional explicit path to libsph_shared.{dylib,so,dll}")
    ap.add_argument("--asr-bin", default=None, help="Optional explicit path to cuckoo_asr binary")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    ap.add_argument("--vad", choices=["off", "auto", "energy", "silero"], default="off", help="Default VAD mode")
    ap.add_argument("--max-tokens", type=int, default=224, help="Max decoded tokens per 30s window")
    ap.add_argument("--max-upload-mb", type=int, default=100, help="Max upload payload size in MB")
    ap.add_argument("--api-key", default=os.environ.get("CUCKOO_API_KEY"), help="Optional Bearer token")
    args = ap.parse_args()

    if args.max_tokens < 1 or args.max_tokens > 448:
        ap.error("--max-tokens must be in 1..448")
    model = load_whisper(
        args.sph,
        backend=args.backend,
        threads=args.threads,
        lib_path=args.lib_path,
        asr_bin=args.asr_bin,
    )
    srv = WhisperHTTPServer(
        (args.host, args.port),
        model=model,
        backend_name=args.backend,
        default_vad=args.vad,
        api_key=args.api_key,
        max_upload_bytes=max(1, args.max_upload_mb) * 1024 * 1024,
        max_tokens=args.max_tokens,
    )
    print(
        f"[CUCKOO-WHISPER API] Listening on http://{args.host}:{args.port}/v1/audio/transcriptions "
        f"(backend={args.backend}, default_vad={args.vad})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[CUCKOO-WHISPER API] Shutting down.", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
