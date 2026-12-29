"""Serve the 100M MCP flagship's newest checkpoint to the site's chat terminal (17 December 2026, Justin: "add the
current latest checkpoint weights as the default model in the chat terminal on the site and then also add the
ability to add public MCP endpoints into the chat terminal so when the model is finished we can test").

An OpenAI-compatible server on this Mac, which the console (nothingup-site, ChatConsoleInner) finds on
localhost:8790 and picks as its default model when the page itself is served from localhost:

    GET  /v1/models              the one model, named with the checkpoint it is on
    POST /v1/chat/completions    streamed or not, with `tools` (OpenAI function schemas) and tool turns
    POST /v1/refresh             fetch the newest finished checkpoint from Azure and load it
    POST /mcp/proxy?url=…        forward one MCP JSON-RPC request to a public https endpoint, for MCP servers
                                 that do not send CORS headers to a browser

A turn is written as the flagship's MCP corpus writes it (the hull screen's few-shot, score_arm.py):

    <tools>\n[{"name","description","parameters"}…]\n</tools>\n<system>…</system>\n
    <question>Q</question>\n<answer><think>…</think><tool_call>{"name","arguments"}</tool_call></answer><end>\n
    <tool_response>{…}</tool_response>\n<answer>final</answer><end>

The flagship is a base model mid-pretraining, not a chat model: it continues this format, it does not follow
instructions. The format is the same one post-training will teach, so the terminal needs no change when the
finished model is dropped in (point --ckpt at it, or let --run find it).

Usage (from nothingup-engine):

    uv run python scripts/serve_flagship.py                 # newest checkpoint of the Stage 1 run, on MPS
    uv run python scripts/serve_flagship.py --ckpt DIR      # a checkpoint already on disk
    uv run python scripts/serve_flagship.py --watch 30      # look for a newer checkpoint every 30 minutes
"""



import argparse
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE / "src"))

RUN_ID = "be94b1a5c150179464b6de105b9c48ecfed8e506"  # screen-20261217-flagship-100m-stage1-75b-2k
SPEC = Path("/Volumes/Thorp/thorp-data/sources/mcp-100m-v2/flagship_100m_spec.json")
TOKENISER = Path("/Volumes/Thorp/thorp-data/tokenisers/7bb89e5bf4d4c107e4de297e140df0d9f6d9e735")
ACCOUNT, CONTAINER = "stnothinguplibrary", "thorp-shards"
TOKENS_PER_STEP = 262_144
MODEL_ID = "nothingup-100m-flagship"
ORIGINS = r"^https?://(localhost|127\.0\.0\.1|\[::1\]|[a-z0-9-]+\.localhost)(:\d+)?$|^https://([a-z0-9-]+\.)?nothingup\.org$"

# the pieces that end a reply, and the marks the reply is read by
STOP = ("</answer>", "<end>", "<question>", "<eos>", "<bos>", "<tool_response>", "<tools>")


def checkpoint_root() -> Path:
    vol = Path("/Volumes/Thorp/thorp-data/checkpoints")
    root = vol / RUN_ID if vol.exists() else Path.home() / ".cache" / "nothingup" / "checkpoints" / RUN_ID
    root.mkdir(parents=True, exist_ok=True)
    return root


def az(*args: str) -> str:
    out = subprocess.run(["az", *args, "--account-name", ACCOUNT, "--auth-mode", "key", "--only-show-errors"],
                         capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(f"az {' '.join(args[:3])} failed: {out.stderr.strip()[:400]}")
    return out.stdout


def newest_remote_step() -> int | None:
    rows = json.loads(az("storage", "blob", "list", "--container-name", CONTAINER, "--prefix",
                         f"checkpoints/{RUN_ID}/", "--query", "[?ends_with(name,'/_COMPLETE')].name", "-o", "json",
                         "--num-results", "*"))
    steps = [int(m.group(1)) for n in rows if (m := re.search(r"/step-(\d+)/_COMPLETE$", n))]
    return max(steps) if steps else None


def fetch_step(step: int) -> Path:
    """The checkpoint's weights and state on this disk, fetched once."""
    d = checkpoint_root() / f"step-{step}"
    if (d / "model.safetensors").exists() and (d / "state.json").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    for f in ("state.json", "model.safetensors"):
        tmp = d / f"{f}.part"
        az("storage", "blob", "download", "--container-name", CONTAINER,
           "--name", f"checkpoints/{RUN_ID}/step-{step}/{f}", "--file", str(tmp), "-o", "none")
        tmp.rename(d / f)
    return d


def newest_local() -> Path | None:
    have = [p for p in checkpoint_root().glob("step-*") if (p / "model.safetensors").exists()]
    return max(have, key=lambda p: int(p.name.split("-")[1])) if have else None


class Flagship:
    """The model and its tokeniser, swapped whole when a newer checkpoint is loaded."""

    def __init__(self, device: str, window: int):
        import torch

        from nothingup.corpus import tokeniser_bpe

        self.torch = torch
        self.device = device
        self.window = window
        self.lock = threading.Lock()
        self.tok = tokeniser_bpe.load_byte_bpe(TOKENISER)
        self.model = None
        self.ckpt: Path | None = None
        self.step = 0
        self.marks = {m: self.tok.tk.token_to_id(m) for m in (
            "<think>", "</think>", "<tool_call>", "</tool_call>", *STOP)}
        self.stop_ids = {self.marks[m] for m in STOP if self.marks.get(m) is not None}

    def load(self, ckpt: Path) -> None:
        from nothingup.kernel import step_torch

        spec = json.loads(SPEC.read_text())["stages"]
        spec = list(spec.values())[0] if isinstance(spec, dict) else spec[0]
        spec = json.loads(json.dumps(spec))
        spec["optim"]["precision"] = "fp32"
        os.environ["NOTHINGUP_DEVICE"] = self.device
        model = step_torch.load_model(spec, self.tok.vocab_size, ckpt)
        model.eval()
        with self.lock:
            self.model, self.ckpt = model, ckpt
            self.step = int(ckpt.name.split("-")[-1]) if ckpt.name.startswith("step-") else 0
        print(f"[flagship] loaded {ckpt} on {self.device}", flush=True)

    @property
    def label(self) -> str:
        if not self.step:
            return f"Ned Kelly 100M ({self.ckpt.name if self.ckpt else 'not loaded'})"
        return f"Ned Kelly 100M · step {self.step:,} ({self.step * TOKENS_PER_STEP / 1e9:.1f}B tokens)"

    # ------------------------------------------------------------------ the prompt

    def render(self, messages: list[dict], tools: list[dict] | None) -> str:
        parts: list[str] = []
        if tools:
            listed = [{"name": t["function"]["name"].replace("__", "."),
                       "description": t["function"].get("description", ""),
                       "parameters": t["function"].get("parameters", {"type": "object", "properties": {}})}
                      for t in tools if t.get("type", "function") == "function" and t.get("function")]
            parts.append("<tools>\n" + json.dumps(listed, ensure_ascii=False) + "\n</tools>\n")
        for m in messages:
            role, content = m.get("role"), text_of(m.get("content"))
            if role == "system" and content.strip():
                parts.append(f"<system>{content.strip()}</system>\n")
            elif role == "user":
                parts.append(f"<question>{content.strip()}</question>\n")
            elif role == "assistant":
                calls = "".join(
                    "<tool_call>" + json.dumps({"name": c["function"]["name"].replace("__", "."),
                                                "arguments": json_or_text(c["function"].get("arguments"))},
                                               ensure_ascii=False) + "</tool_call>"
                    for c in m.get("tool_calls") or [])
                parts.append(f"<answer>{content.strip()}{calls}</answer><end>\n")
            elif role == "tool":
                parts.append(f"<tool_response>{content.strip()}</tool_response>\n")
        parts.append("<answer>")
        return "".join(parts)

    # ------------------------------------------------------------------ the drawing

    def _tool_grammar(self, tools: list[dict] | None, constrained_tools: bool):
        if not constrained_tools or not tools:
            return None
        from nothingup.eval.constrained import ToolCallGrammarProcessor

        names: list[str] = []
        schemas: dict[str, dict] = {}
        for t in tools:
            if t.get("type", "function") != "function":
                continue
            fn = t.get("function")
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            norm = str(fn["name"]).replace("__", ".")
            names.append(norm)
            params = fn.get("parameters")
            if isinstance(params, dict):
                schemas[norm] = params
        if not names:
            return None
        return ToolCallGrammarProcessor(self.tok, tuple(names), tool_schemas=schemas)

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, top_p: float, min_p: float,
                 repeat_penalty: float, stop_flag: threading.Event, tools: list[dict] | None = None,
                 constrained_tools: bool = True):
        """Yields token ids, one at a time, until a reply-ending mark, the budget or the caller's stop."""
        torch = self.torch
        ids = self.tok.encode(prompt)
        prompt_len = len(ids)
        grammar = self._tool_grammar(tools, constrained_tools)
        with self.lock:
            model = self.model
        for step_idx in range(max_tokens):
            if stop_flag.is_set():
                return
            ctx = ids[-self.window:]
            with torch.no_grad():
                logits = model(torch.tensor([ctx], device=model.device))[0, -1].float()
            if repeat_penalty and repeat_penalty != 1.0:
                seen = torch.tensor(sorted(set(ids[-64:])), device=logits.device)
                vals = logits[seen]
                logits[seen] = torch.where(vals > 0, vals / repeat_penalty, vals * repeat_penalty)
            if grammar is not None:
                logits = grammar(step_idx, [ids[prompt_len:]], logits.unsqueeze(0))[0]
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                probs = torch.softmax(logits / temperature, -1)
                if min_p > 0:
                    probs = torch.where(probs < probs.max() * min_p, torch.zeros_like(probs), probs)
                if 0 < top_p < 1:
                    sp, si = probs.sort(descending=True)
                    keep = sp.cumsum(-1) - sp < top_p
                    probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
                nxt = int(torch.multinomial(probs / probs.sum(), 1))
            if nxt in self.stop_ids:
                return
            ids.append(nxt)
            yield nxt


def text_of(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def json_or_text(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v if v is not None else {}


class Reader:
    """Splits the drawn tokens into the reply's three streams: thinking, the answer's text, and tool calls."""

    def __init__(self, ship: Flagship, wire_names: dict[str, str]):
        self.ship, self.wire = ship, wire_names
        self.mode = "text"
        self.buf: list[int] = []
        self.sent = ""
        self.calls: list[dict] = []

    def _flush_text(self) -> str:
        whole = self.ship.tok.decode(self.buf)
        if whole.endswith("�"):  # half a character: wait for the rest
            return ""
        out, self.sent = whole[len(self.sent):], whole
        return out

    def feed(self, t: int) -> list[tuple[str, object]]:
        mk = self.ship.marks
        out: list[tuple[str, object]] = []
        if t in (mk["<think>"], mk["</think>"], mk["<tool_call>"], mk["</tool_call>"]):
            rest = self._flush_text()
            if rest and self.mode in ("text", "think"):
                out.append(("reasoning" if self.mode == "think" else "text", rest))
            if t == mk["<think>"]:
                self.mode = "think"
            elif t == mk["</think>"]:
                self.mode = "text"
            elif t == mk["<tool_call>"]:
                self.mode = "call"
            else:
                call = self._call(self.ship.tok.decode(self.buf))
                if call:
                    self.calls.append(call)
                    out.append(("call", call))
                self.mode = "text"
            self.buf, self.sent = [], ""
            return out
        self.buf.append(t)
        if self.mode != "call":
            piece = self._flush_text()
            if piece:
                out.append(("reasoning" if self.mode == "think" else "text", piece))
        return out

    def _call(self, raw: str) -> dict | None:
        try:
            d = json.loads(raw.strip())
        except ValueError:
            return {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                    "function": {"name": "invalid_tool_call", "arguments": json.dumps({"raw": raw.strip()[:2000]})}}
        name = str(d.get("name", ""))
        args = d.get("arguments", {})
        return {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                "function": {"name": self.wire.get(name, name),
                             "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}


def public_https(url: str) -> bool:
    """Only a public https address may be proxied: never this machine or its network."""
    u = urlparse(url)
    if u.scheme != "https" or not u.hostname:
        return False
    host = u.hostname.strip().lower()
    if host in ("localhost", "metadata.google.internal") or host.endswith((".local", ".internal")):
        return False
    try:
        infos = socket.getaddrinfo(host, u.port or 443, proto=socket.IPPROTO_TCP)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (
                not ip.is_global
                or ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
            ):
                return False
    except (socket.gaierror, ValueError):
        return False
    return True


def build_app(ship: Flagship, args):
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    app = FastAPI(title="Ned Kelly 100M, the flagship")

    @app.middleware("http")
    async def private_network(request: Request, call_next):
        # Chrome's Local Network Access: allow only for loopback Origins, never arbitrary websites.
        resp = await call_next(request)
        if request.headers.get("access-control-request-private-network"):
            origin = (request.headers.get("origin") or "").strip()
            parsed_origin = urlparse(origin) if origin else None
            origin_host = (parsed_origin.hostname or "").lower() if parsed_origin else ""
            if origin_host in ("localhost", "127.0.0.1", "::1"):
                resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp

    app.add_middleware(CORSMiddleware, allow_origin_regex=ORIGINS, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["Mcp-Session-Id", "WWW-Authenticate"])

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{
            "id": MODEL_ID, "object": "model", "owned_by": "Nothing Up", "label": ship.label,
            "step": ship.step, "tokens": ship.step * TOKENS_PER_STEP, "checkpoint": str(ship.ckpt),
            "meta": {"n_ctx_train": args.window}}]}

    @app.post("/v1/refresh")
    def refresh():
        step = newest_remote_step()
        if step and step != ship.step:
            ship.load(fetch_step(step))
        return {"step": ship.step, "label": ship.label}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        tools = body.get("tools") or None
        wire = {t["function"]["name"].replace("__", "."): t["function"]["name"] for t in tools or [] if t.get("function")}
        prompt = ship.render(body.get("messages") or [], tools)
        knobs = dict(
            max_tokens=int(min(body.get("max_tokens") or body.get("max_completion_tokens") or 512, args.max_tokens)),
            temperature=float(body.get("temperature", 0.7)), top_p=float(body.get("top_p", 0.9)),
            min_p=float(body.get("min_p", 0.05)), repeat_penalty=float(body.get("repeat_penalty", 1.1)))
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:16]}", int(time.time())
        n_prompt = len(ship.tok.encode(prompt))
        stop = threading.Event()

        def chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> str:
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                d["usage"] = usage
            return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"

        def run():
            reader, n = Reader(ship, wire), 0
            for t in ship.generate(
                prompt,
                stop_flag=stop,
                tools=tools,
                constrained_tools=bool(body.get("constrained_tools", True)),
                **knobs,
            ):
                n += 1
                yield from reader.feed(t)
            if reader.mode == "call":
                # a call she opened and never closed (out of tokens, or she stopped): pass it on, so the test bench
                # shows it and marks it, rather than an empty answer. Unparseable, it comes as invalid_tool_call.
                call = reader._call(ship.tok.decode(reader.buf))
                if call:
                    reader.calls.append(call)
                    yield "call", call
            else:
                tail = reader._flush_text()
                if tail:
                    yield ("reasoning" if reader.mode == "think" else "text"), tail
            finish = "tool_calls" if reader.calls else ("length" if n >= knobs["max_tokens"] else "stop")
            yield "done", (finish, n)

        if body.get("stream"):
            def stream():
                try:
                    yield chunk({"role": "assistant", "content": ""})
                    k = 0
                    for kind, val in run():
                        if kind == "text":
                            yield chunk({"content": val})
                        elif kind == "reasoning":
                            yield chunk({"reasoning_content": val})
                        elif kind == "call":
                            yield chunk({"tool_calls": [{"index": k, **val}]})
                            k += 1
                        else:
                            finish, n = val
                            yield chunk({}, finish, {"prompt_tokens": n_prompt, "completion_tokens": n,
                                                     "total_tokens": n_prompt + n})
                    yield "data: [DONE]\n\n"
                finally:
                    stop.set()
            return StreamingResponse(stream(), media_type="text/event-stream")

        text, think, calls, finish, n = "", "", [], "stop", 0
        for kind, val in run():
            if kind == "text":
                text += val
            elif kind == "reasoning":
                think += val
            elif kind == "call":
                calls.append(val)
            else:
                finish, n = val
        msg = {"role": "assistant", "content": text.strip()}
        if think:
            msg["reasoning_content"] = think.strip()
        if calls:
            msg["tool_calls"] = calls
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}})

    # POST for MCP itself and for a sign-in service's register and token requests; GET for the sign-in metadata
    # documents (/.well-known/...). The server's WWW-Authenticate comes back, since it says where to sign in.
    @app.api_route("/mcp/proxy", methods=["GET", "POST"])
    async def mcp_proxy(request: Request, url: str):
        if not public_https(url):
            return JSONResponse({"error": "only a public https MCP endpoint can be proxied"}, status_code=400)
        max_req_bytes = 64 * 1024
        max_resp_bytes = 512 * 1024
        # Never forward Authorization headers to arbitrary external origins.
        fwd = {k: v for k, v in request.headers.items()
               if k.lower() in ("content-type", "accept", "mcp-session-id", "mcp-protocol-version")}
        req_chunks: list[bytes] = []
        req_total = 0
        if request.method != "GET":
            async for chunk in request.stream():
                if not chunk:
                    continue
                req_total += len(chunk)
                if req_total > max_req_bytes:
                    return JSONResponse({"error": "request body too large"}, status_code=413)
                req_chunks.append(chunk)
        req_body = b"".join(req_chunks)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            async with client.stream(
                request.method,
                url,
                content=None if request.method == "GET" else req_body,
                headers=fwd,
            ) as r:
                resp_chunks: list[bytes] = []
                resp_total = 0
                async for buf in r.aiter_bytes(chunk_size=65_536):
                    if not buf:
                        continue
                    resp_total += len(buf)
                    if resp_total > max_resp_bytes:
                        return JSONResponse({"error": "upstream response exceeded size cap"}, status_code=502)
                    resp_chunks.append(buf)
                keep = {k: v for k, v in r.headers.items() if k.lower() in ("content-type", "mcp-session-id", "www-authenticate")}
                return Response(b"".join(resp_chunks), status_code=r.status_code, headers=keep)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, help="a checkpoint directory on disk (default: the run's newest)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--window", type=int, default=4096, help="tokens of context read (trained at 2,048)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--watch", type=float, default=0, help="minutes between looks for a newer checkpoint (0: off)")
    ap.add_argument("--offline", action="store_true", help="do not ask Azure: use the newest checkpoint on disk")
    args = ap.parse_args()

    ship = Flagship(args.device, args.window)
    ckpt = args.ckpt
    if ckpt is None and not args.offline:
        try:
            step = newest_remote_step()
            ckpt = fetch_step(step) if step else None
        except Exception as e:  # no az login, no network: fall back to what is here
            print(f"[flagship] could not ask Azure ({e}); using the newest checkpoint on disk", flush=True)
    ckpt = ckpt or newest_local()
    if ckpt is None:
        sys.exit("no checkpoint: pass --ckpt, or log in with `az login` so the newest can be fetched")
    ship.load(ckpt)

    if args.watch > 0 and not args.ckpt:
        def watch():
            while True:
                time.sleep(args.watch * 60)
                try:
                    step = newest_remote_step()
                    if step and step > ship.step:
                        ship.load(fetch_step(step))
                except Exception as e:
                    print(f"[flagship] watch: {e}", flush=True)
        threading.Thread(target=watch, daemon=True).start()

    import uvicorn
    uvicorn.run(build_app(ship, args), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
