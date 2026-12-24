#!/usr/bin/env python3
"""Single-frame HTTP inference for PlugAlign 2B Box."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "train"))
from box_task import (  # noqa: E402
    DEFAULT_LORA_DIR, DEFAULT_MODEL_ID, MAX_NEW_TOKENS, make_prompt_text, parse_prediction,
)
from qwen_inference import FrameGenerator, load_inference_model  # noqa: E402
from socket_quad import order_image_quad, recover_alignment  # noqa: E402

MAX_BODY_BYTES = 32 * 1024 * 1024


def parse_quad_prediction(text: str) -> dict | None:
    parsed = parse_prediction(text)
    if parsed is None:
        return None
    corners = parsed["socket_quad"]
    try:
        # Unit side is sufficient to validate the projection; no physical scale is returned.
        center, _ = recover_alignment(parsed["plug"], corners, 1.0)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not all(0 <= v <= 1000 for v in center):
        return None
    parsed["socket_quad"] = order_image_quad(corners, (1000, 1000))
    return parsed


def extract_image_bytes(content_type: str, body: bytes) -> bytes:
    if not content_type.lower().startswith("multipart/form-data"):
        return body
    msg = BytesParser(policy=email_default_policy).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    )
    if not msg.is_multipart():
        raise ValueError("Malformed multipart/form-data payload.")
    fallback = None
    for part in msg.iter_parts():
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        if part.get_filename() or part.get_content_maintype() == "image":
            return payload
        fallback = fallback or payload
    if fallback is None:
        raise ValueError("No image part found in multipart/form-data payload.")
    return fallback


class Predictor:
    def __init__(
        self,
        model_id: str,
        lora_dir: Path | None,
        device: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
        warmup: bool = True,
        *,
        prefix_cache: bool = True,
        cuda_graph: bool = False,
    ):
        self.model_id = model_id
        label = lora_dir.relative_to(REPO_ROOT) if lora_dir == DEFAULT_LORA_DIR else lora_dir
        self.lora_dir = str(label) if label else None
        self.device = torch.device(device)
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("--cuda-graph requires a CUDA device")
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()

        t0 = time.monotonic()
        model, self.processor = load_inference_model(model_id, lora_dir, self.device)
        self.prompt_text = make_prompt_text(self.processor)
        self.generator = FrameGenerator(model, self.processor, prefix_cache=prefix_cache, cuda_graph=cuda_graph)
        print(
            f"[server] Loaded model={model_id} lora={self.lora_dir} task=image-quad "
            f"prefix_cache={prefix_cache} cuda_graph={cuda_graph} on {self.device} "
            f"in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        if warmup:
            tw = time.monotonic()
            self.predict_raw(Image.new("RGB", (640, 480) if cuda_graph else (64, 48)))
            print(f"[server] Warmup finished in {(time.monotonic() - tw) * 1000:.0f} ms", flush=True)

    def predict_raw(self, image: Image.Image) -> tuple[str, float]:
        with self._lock, torch.inference_mode():
            t0 = time.monotonic()
            inputs = self.processor(text=self.prompt_text, images=image, return_tensors="pt")
            inputs = inputs.to(self.device, non_blocking=True)
            new_ids = self.generator.generate(inputs, self.max_new_tokens)
            text = self.processor.decode(new_ids[0].tolist(), skip_special_tokens=True)
            return text, (time.monotonic() - t0) * 1000


class PlugAlignHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, predictor: Predictor):
        self.predictor = predictor
        super().__init__(server_address, PlugAlignHandler)


class PlugAlignHandler(BaseHTTPRequestHandler):
    server: PlugAlignHTTPServer

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, status: int, payload: dict, latency_ms: float | None = None) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if latency_ms is not None:
            self.send_header("X-Latency-Ms", f"{latency_ms:.1f}")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.partition("?")[0] != "/health":
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
        pred = self.server.predictor
        self._send_json(HTTPStatus.OK, {
            "status": "ok",
            "device": str(pred.device),
            "model_id": pred.model_id,
            "lora_dir": pred.lora_dir,
            "task": "image-quad",
            "prefix_cache": pred.generator.prefix_cache,
            "cuda_graph": pred.generator.cuda_graph,
        })

    def do_POST(self) -> None:
        if self.path.partition("?")[0] != "/predict":
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        content_len_hdr = self.headers.get("Content-Length")
        if content_len_hdr is None:
            return self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "missing_content_length"})
        try:
            content_len = int(content_len_hdr)
        except ValueError:
            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
        if content_len <= 0:
            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty_body"})
        if content_len > MAX_BODY_BYTES:
            return self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "payload_too_large"})

        body = self.rfile.read(content_len)
        content_type = self.headers.get("Content-Type", "")
        try:
            img_bytes = extract_image_bytes(content_type, body)
            with Image.open(io.BytesIO(img_bytes)) as im:
                image = im.convert("RGB")
        except (ValueError, OSError) as exc:
            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_image", "detail": str(exc)})

        pred = self.server.predictor
        raw_text, latency_ms = pred.predict_raw(image)
        parsed = parse_quad_prediction(raw_text)
        info = f"[predict] {image.width}x{image.height} ({latency_ms:.0f} ms)"
        if parsed is None:
            print(f"{info} INVALID: {raw_text!r}", flush=True)
            return self._send_json(
                HTTPStatus.BAD_GATEWAY, {"error": "invalid_model_output", "raw": raw_text}, latency_ms,
            )
        print(f"{info} -> {raw_text}", flush=True)
        self._send_json(HTTPStatus.OK, parsed, latency_ms)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PlugAlign HTTP server (default: original 2B Box, step 20,000).")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base or merged model (default: %(default)s).")
    ap.add_argument("--lora-dir", type=Path, help=f"LoRA directory (2B Box: local_eval/{DEFAULT_LORA_DIR.name}).")
    ap.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0.")
    ap.add_argument("--host", default="0.0.0.0", help="Bind address.")
    ap.add_argument("--port", type=int, default=18000, help="Bind port.")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="Reuse the text prefix across frames. Disable for original full-prefill inference.")
    ap.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction,
                    help="Replay single-token decoding (on by default for 2B Box on CUDA).")
    ap.add_argument("--no-warmup", action="store_true", help="Skip startup dummy inference warmup.")
    args = ap.parse_args(argv)
    box = args.model_id == DEFAULT_MODEL_ID
    if box and args.lora_dir is None:
        args.lora_dir = DEFAULT_LORA_DIR
    if args.cuda_graph is None:
        args.cuda_graph = box and torch.device(args.device).type == "cuda"
    return args


def main() -> None:
    args = parse_args()
    predictor = Predictor(
        args.model_id, args.lora_dir, args.device, args.max_new_tokens,
        warmup=not args.no_warmup, prefix_cache=args.prefix_cache, cuda_graph=args.cuda_graph,
    )
    with PlugAlignHTTPServer((args.host, args.port), predictor) as server:
        print(f"[server] Listening on http://{args.host}:{server.server_port} (GET /health, POST /predict)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[server] Shutting down...", flush=True)


if __name__ == "__main__":
    main()
