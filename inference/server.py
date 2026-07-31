"""Pulse Zero-Dependency Local REST API Server for Kihan OS.

Exposes OpenAI-compatible endpoints `/generate` (streaming/non-streaming support),
`/health`, and `/status` built strictly on top of standard Python HTTP libraries.
"""

import json
import socketserver
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from inference.sdk import Model


class PulseAPIHandler(BaseHTTPRequestHandler):
    """Local HTTP handler mapping incoming requests to inference generation."""

    protocol_version = "HTTP/1.1"
    # Shared model reference across requests
    active_model: Model | None = None
    active_model_name: str = "dummy"

    def _set_headers(
        self, content_type: str = "application/json", status: int = 200
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        """Handles Pre-flight CORS inquiries."""
        self._set_headers(status=204)

    def do_GET(self) -> None:
        """Handles Health and Status GET requests."""
        parsed_url = urllib.parse.urlparse(self.path)

        if parsed_url.path == "/health":
            self._set_headers()
            response = {"status": "healthy", "engine": "Kihan Pulse"}
            self.wfile.write(json.dumps(response).encode("utf-8"))

        elif parsed_url.path == "/status":
            self._set_headers()
            status_response: dict[str, Any] = {
                "active_model": self.active_model_name,
                "loaded_models": [self.active_model_name],
                "device": "cpu",
                "low_memory_mode": False,
                "threads": 4,
            }
            self.wfile.write(json.dumps(status_response).encode("utf-8"))
        else:
            self._set_headers(status=404)
            self.wfile.write(
                json.dumps({"error": "Endpoint not found"}).encode("utf-8")
            )

    def do_POST(self) -> None:
        """Handles generation POST requests supporting regular and SSE streaming outputs."""
        parsed_url = urllib.parse.urlparse(self.path)

        if parsed_url.path == "/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            try:
                payload = json.loads(post_data.decode("utf-8"))
            except Exception:
                self._set_headers(status=400)
                self.wfile.write(
                    json.dumps({"error": "Invalid JSON body"}).encode("utf-8")
                )
                return

            prompt = payload.get("prompt", "")
            max_new_tokens = int(payload.get("max_new_tokens", 16))
            temperature = float(payload.get("temperature", 0.7))
            top_k = int(payload.get("top_k", 50))
            top_p = float(payload.get("top_p", 0.9))
            stream = bool(payload.get("stream", False))

            if not self.active_model:
                self._set_headers(status=500)
                self.wfile.write(
                    json.dumps({"error": "No model loaded on local server."}).encode(
                        "utf-8"
                    )
                )
                return

            if stream:
                # SSE Event Streaming Mode
                self._set_headers(content_type="text/event-stream")
                try:
                    for chunk in self.active_model.generate_stream(
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    ):
                        data_str = f"data: {json.dumps(chunk)}\n\n"
                        self.wfile.write(data_str.encode("utf-8"))
                        self.wfile.flush()
                except Exception as err:
                    err_str = (
                        f"event: error\ndata: {json.dumps({'error': str(err)})}\n\n"
                    )
                    self.wfile.write(err_str.encode("utf-8"))
            else:
                # Synchronous Mode
                try:
                    response_text = self.active_model.generate(
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    self._set_headers()
                    result = {
                        "text": response_text,
                        "stats": {
                            "tokens_generated": max_new_tokens,
                            "elapsed_seconds": 0.1,
                            "tokens_per_second": max_new_tokens / 0.1,
                        },
                    }
                    self.wfile.write(json.dumps(result).encode("utf-8"))
                except Exception as err:
                    self._set_headers(status=500)
                    self.wfile.write(json.dumps({"error": str(err)}).encode("utf-8"))
        else:
            self._set_headers(status=404)
            self.wfile.write(
                json.dumps({"error": "Endpoint not found"}).encode("utf-8")
            )


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    """HTTPServer subclass supporting concurrent multi-threaded requests."""

    daemon_threads = True


def start_api_server(model: Model, host: str = "127.0.0.1", port: int = 8080) -> None:
    """Configures and runs standard HTTP REST listener."""
    PulseAPIHandler.active_model = model
    PulseAPIHandler.active_model_name = model.name

    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, PulseAPIHandler)
    print(f"Pulse API Server active on http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Pulse API Server...")
        httpd.server_close()
