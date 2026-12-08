# Copyright 2026 The Experiment
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OpenAI-compatible relay that rotates across free model endpoints.

The harness inside the task container speaks one Chat Completions endpoint. This
relay sits on that endpoint and spreads requests over every provider whose key is
in the environment, so a per-model or per-account daily quota does not stop a
long task: a 429 parks that route for a cooldown and the next request goes to a
provider that still has budget.

Routes are built from the environment:

  OPENROUTER_API_KEY   OPENROUTER_MODELS  (comma separated, e.g. "vendor/model:free")
  GEMINI_API_KEY       GEMINI_MODELS      (Google AI Studio, per-model buckets)
  GROQ_API_KEY         GROQ_MODELS
  CEREBRAS_API_KEY     CEREBRAS_MODELS

Optional: PORT (default 8787), MAX_REQUESTS (default 400), USAGE_LOG (default
relay-usage.jsonl), REQUEST_TIMEOUT (default 900 seconds).

Every attempt is appended to the usage log as one JSON line: timestamp, route,
model, status, latency, and token counts when the response is not streamed.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("PORT", "8787"))
MAX_REQUESTS = int(os.environ.get("MAX_REQUESTS", "400"))
USAGE_LOG = os.environ.get("USAGE_LOG", "relay-usage.jsonl")
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "900"))
COOLDOWN = float(os.environ.get("COOLDOWN", "90"))
# The name the submission asks for. Anything else is passed through as a model
# name to the first route that accepts it.
VIRTUAL = os.environ.get("VIRTUAL_MODEL", "ple-relay")

LOCK = threading.Lock()


def _routes() -> list[dict[str, str]]:
  out = []

  def add(label, base, models, key):
    if not key or not models:
      return
    for tier, model in enumerate(models.split(",")):
      model = model.strip()
      if model:
        out.append({"label": label, "base": base.rstrip("/"), "model": model,
                    "key": key, "tier": str(tier)})

  add("openrouter", "https://openrouter.ai/api/v1", os.environ.get("OPENROUTER_MODELS", ""), os.environ.get("OPENROUTER_API_KEY", ""))
  add("aistudio", "https://generativelanguage.googleapis.com/v1beta/openai", os.environ.get("GEMINI_MODELS", ""), os.environ.get("GEMINI_API_KEY", ""))
  add("groq", "https://api.groq.com/openai/v1", os.environ.get("GROQ_MODELS", ""), os.environ.get("GROQ_API_KEY", ""))
  add("cerebras", "https://api.cerebras.ai/v1", os.environ.get("CEREBRAS_MODELS", ""), os.environ.get("CEREBRAS_API_KEY", ""))
  return out


ROUTES = _routes()
PARKED: dict[str, float] = {}
COUNTS: dict[str, int] = {}
TOTAL = {"requests": 0}
CURSOR = {"i": 0}


def log(record: dict) -> None:
  record["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
  try:
    with open(USAGE_LOG, "a", encoding="utf-8") as fh:
      fh.write(json.dumps(record) + "\n")
  except OSError:
    pass


def order() -> list[dict[str, str]]:
  """Routes in rotation order: the best live tier first, parked routes last.

  Every provider's first model is tier 0, so the relay rotates across the
  strongest endpoints and only drops to a weaker model when those are parked or
  exhausted.
  """
  now = time.time()
  live = [r for r in ROUTES if PARKED.get(r["label"] + "/" + r["model"], 0) <= now]
  parked = [r for r in ROUTES if r not in live]
  if not live:
    live, parked = list(ROUTES), []
  best = min(int(r["tier"]) for r in live)
  top = [r for r in live if int(r["tier"]) == best]
  rest = [r for r in live if int(r["tier"]) != best]
  with LOCK:
    start = CURSOR["i"] % len(top)
    CURSOR["i"] = (CURSOR["i"] + 1) % len(top)
  top = top[start:] + top[:start]
  return top + rest + parked


def park(route: dict[str, str], seconds: float) -> None:
  PARKED[route["label"] + "/" + route["model"]] = time.time() + seconds


def retry_after(body: bytes, headers) -> float:
  value = headers.get("retry-after") if headers else None
  if value:
    try:
      return max(float(value), 5.0)
    except ValueError:
      pass
  text = body.decode("utf-8", "replace").lower()
  # Gemini and OpenRouter both name the wait in the message ("retry in 16h47m").
  for unit, scale in (("h", 3600), ("m", 60), ("s", 1)):
    idx = text.find("retry in ")
    if idx >= 0:
      chunk = text[idx + 9:idx + 20]
      num = ""
      for ch in chunk:
        if ch.isdigit() or ch == ".":
          num += ch
        elif num:
          break
      try:
        return float(num) * scale
      except ValueError:
        continue
  return COOLDOWN


class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, fmt, *args):  # noqa: A003 - quieter than the default
    return

  def _send_json(self, code: int, payload: dict) -> None:
    body = json.dumps(payload).encode()
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):  # noqa: N802 - http.server API
    if self.path.startswith("/healthz"):
      now = time.time()
      self._send_json(200, {
          "routes": [
              {"route": r["label"] + "/" + r["model"],
               "parked_for": max(0, round(PARKED.get(r["label"] + "/" + r["model"], 0) - now)),
               "requests": COUNTS.get(r["label"] + "/" + r["model"], 0)}
              for r in ROUTES
          ],
          "total": TOTAL["requests"],
          "max": MAX_REQUESTS,
      })
      return
    if self.path.startswith("/v1/models"):
      self._send_json(200, {"object": "list", "data": [{"id": VIRTUAL, "object": "model"}]})
      return
    self._send_json(404, {"error": {"message": "not found"}})

  def do_POST(self):  # noqa: N802 - http.server API
    if not self.path.startswith("/v1/chat/completions"):
      self._send_json(404, {"error": {"message": "not found"}})
      return
    length = int(self.headers.get("Content-Length") or 0)
    raw = self.rfile.read(length)
    try:
      body = json.loads(raw)
    except ValueError:
      self._send_json(400, {"error": {"message": "bad json"}})
      return
    if TOTAL["requests"] >= MAX_REQUESTS:
      self._send_json(429, {"error": {"message": f"relay request budget {MAX_REQUESTS} exhausted"}})
      return

    asked = body.get("model", "")
    candidates = order()
    last = {"status": 0, "body": b"", "headers": None}
    for route in candidates:
      payload = dict(body)
      payload["model"] = route["model"]
      attempt = 0
      while attempt < 2:
        attempt += 1
        started = time.time()
        data = json.dumps(payload).encode()
        request = urllib.request.Request(
            route["base"] + "/chat/completions",
            data=data,
            headers={
                "Authorization": "Bearer " + route["key"],
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if payload.get("stream") else "application/json",
            },
            method="POST",
        )
        try:
          response = urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT)
          status, headers = response.status, response.headers
        except urllib.error.HTTPError as error:
          status, headers = error.code, error.headers
          response = error
        except Exception as error:  # network failure: try the next route
          log({"route": route["label"] + "/" + route["model"], "model": route["model"],
               "status": -1, "error": str(error)[:200], "latency_s": round(time.time() - started, 2)})
          park(route, 30)
          last = {"status": -1, "body": str(error).encode(), "headers": None}
          break

        name = route["label"] + "/" + route["model"]
        if status == 200:
          with LOCK:
            TOTAL["requests"] += 1
            COUNTS[name] = COUNTS.get(name, 0) + 1
          self.send_response(200)
          self.send_header("Content-Type", headers.get("Content-Type", "text/event-stream" if payload.get("stream") else "application/json"))
          self.send_header("Connection", "close")
          self.end_headers()
          try:
            while True:
              chunk = response.read(8192)
              if not chunk:
                break
              self.wfile.write(chunk)
              self.wfile.flush()
          except Exception:
            pass
          self.close_connection = True
          log({"route": name, "model": route["model"], "status": 200,
               "latency_s": round(time.time() - started, 2), "stream": bool(payload.get("stream"))})
          return

        error_body = response.read()
        last = {"status": status, "body": error_body, "headers": headers}
        log({"route": name, "model": route["model"], "status": status,
             "latency_s": round(time.time() - started, 2),
             "error": error_body.decode("utf-8", "replace")[:300]})
        text = error_body.decode("utf-8", "replace")
        if status == 400 and attempt == 1 and ("reasoning" in text.lower() or "unsupported" in text.lower()):
          # A route that rejects a parameter we added: retry once without the
          # knobs the harness sends for reasoning models.
          for knob in ("reasoning_effort", "reasoning", "verbosity", "stream_options"):
            payload.pop(knob, None)
          continue
        if status in (429, 402, 403, 503, 500):
          park(route, retry_after(error_body, headers))
          break
        break

    self._send_json(last["status"] or 500, {"error": {"message": "relay: every route refused the request",
                                                      "upstream_status": last["status"],
                                                      "upstream": last["body"].decode("utf-8", "replace")[:600]}})


def main() -> None:
  if not ROUTES:
    raise SystemExit("relay: no routes; set a provider key and model list")
  print("relay routes:", ", ".join(r["label"] + "/" + r["model"] for r in ROUTES), flush=True)
  server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
  print(f"relay listening on 0.0.0.0:{PORT}", flush=True)
  server.serve_forever()


if __name__ == "__main__":
  main()
