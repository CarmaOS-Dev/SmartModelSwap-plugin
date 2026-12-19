"""Introspection of an installed Basalt build, for the model editor.

`basalt serve` takes two sets of flags on one line: the server's (argparse in
serve/config.py, listed by `basalt serve --help`) and the engine's, which the
server passes on as typed (`basalt --help`; `basalt --list-flags` is the
authoritative list). When a name is in both (--gpu, --vision, --grammar,
--kv-pool, sampling) the server parses it first, so its form wins here too.

The parameter catalogue = the curated groups below, each flag checked against
the build, plus the flags the build has that the groups leave out. Parsed help
is cached on disk keyed by the binary and serve/config.py (path + mtime).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional

from . import osproc
from .i18n import t
from .llama_help import HelpInfo

_mem_cache: dict = {}

# ------------------------------------------------------------------ parsing

_ENTRY = re.compile(r"^ {1,4}(-{1,2}[A-Za-z].*)$")
_FLAG = re.compile(r"^-{1,2}[A-Za-z][A-Za-z0-9_.-]*,?$")
_LITERAL = re.compile(r"^[a-z0-9][a-z0-9_.:+-]*$")


def _is_placeholder(tok: str) -> bool:
    """A metavar (N, FILE, [N|all], {on,off}, fp16|int8, A,B,..|all), not prose."""
    return (not re.search(r"[a-z]", tok) or "|" in tok or tok[:1] in "[{<"
            or bool(re.match(r"^[A-Z]", tok)))


def _options(ph: str) -> list[str]:
    if ph.startswith("{") and ph.endswith("}"):
        return [o.strip() for o in ph[1:-1].split(",") if o.strip()]
    if ph.startswith("["):
        return []
    parts = ph.split("|")
    if all(_LITERAL.match(p) for p in parts):
        return parts
    return []


def parse_help(text: str, section: str) -> list[dict]:
    """`--help` text (argparse or the engine's) -> HelpInfo entries.

    A line may hold several flags (`--top-k N --top-p F`): one entry each.
    A flag listed on several lines (`--kv fp16|int8`, `--kv nvfp4`) is one
    entry whose options are the union."""
    out: list[dict] = []
    by_flag: dict[str, dict] = {}
    cur: list[dict] = []
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        m = _ENTRY.match(line)
        if not m:
            if line[:1] not in ("", " "):
                cur = []          # usage:, options:, a subcommand header
            elif cur and line.strip():
                for e in cur:
                    e["description"] = (e["description"] + " " + line.strip()).strip()
            continue
        body = m.group(1)
        parts = re.split(r"\s{2,}", body, maxsplit=1)
        if len(parts) == 2:
            toks, desc = parts[0].split(), parts[1]
        else:                      # `--gap-warnings [N|all] a warning line ...`
            toks, rest = body.split(), []
            for i, tok in enumerate(toks):
                if i and not _FLAG.match(tok) and not _is_placeholder(tok):
                    toks, rest = toks[:i], toks[i:]
                    break
            desc = " ".join(rest)
        groups: list[dict] = []
        alias = False
        for tok in toks:
            if _FLAG.match(tok):
                flag = tok.rstrip(",")
                if alias and groups:
                    groups[-1]["flags"].append(flag)
                else:
                    groups.append({"flags": [flag], "ph": []})
                alias = tok.endswith(",")
            elif groups:
                groups[-1]["ph"].append(tok)
                alias = False
        cur = []
        for g in groups:
            ph = " ".join(g["ph"])
            prev = next((by_flag[f] for f in g["flags"] if f in by_flag), None)
            if prev is not None:   # the same flag again: another value it takes
                for o in _options(ph):
                    if o not in prev["options"]:
                        prev["options"].append(o)
                prev["description"] = (prev["description"] + " | " + (ph + ": " if ph else "") + desc).strip()
                cur.append(prev)
                continue
            e = {"flags": g["flags"], "placeholder": ph, "description": desc.strip(), "env": "",
                 "options": _options(ph), "removed": False, "deprecated": False, "section": section}
            out.append(e)
            for f in g["flags"]:
                by_flag[f] = e
            cur.append(e)
    return out


def merge(server: list[dict], engine: list[dict], engine_flags: Optional[set]) -> list[dict]:
    """Server entries, then the engine's it does not shadow. With the engine's
    own flag list, help lines it does not accept are dropped and flags it has
    without a help line are added bare."""
    out = list(server)
    seen = {f for e in server for f in e["flags"]}
    for e in engine:
        flags = [f for f in e["flags"] if f not in seen and (engine_flags is None or f in engine_flags)]
        if flags:
            out.append({**e, "flags": flags})
            seen.update(flags)
    for f in sorted(engine_flags or ()):
        if f not in seen:
            out.append({"flags": [f], "placeholder": "", "description": "", "env": "", "options": [],
                        "removed": False, "deprecated": False, "section": "engine", "bare": True})
            seen.add(f)
    return out


def with_aliases(info: HelpInfo, aliases: dict) -> HelpInfo:
    """SMP writes some flags in llama.cpp spelling (-c, --temp) and the engine
    renames them at launch: they are known flags of this build too.

    The server switches the engine also spells `--flag on|off` get an optional
    value, so `--kv-pool off` is read as one row (and fix_rows turns it into
    `--no-kv-pool`) instead of a switch that flips it on and a dropped `off`."""
    for src, dst in aliases.items():
        e = info.flag_map.get(dst)
        if e is not None:
            info.flag_map.setdefault(src, e)
    for flag in _SWITCHES:
        e = info.flag_map.get(flag)
        if e is not None and not e["placeholder"]:
            e["placeholder"] = "[on|off]"
    return info


# ------------------------------------------------------------------ discovery

def _run(argv: list[str], env: Optional[dict]) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=30, env=env,
                           **osproc.no_window())
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return -1, ""


def _cache_key(binary: str) -> str:
    real = os.path.realpath(binary)
    key = f"{real}:{os.path.getmtime(binary)}"
    cfg = Path(real).parent.parent / "serve" / "config.py"   # bin/basalt -> serve/config.py
    if cfg.is_file():
        key += f":{cfg.stat().st_mtime}"
    return key


def get_help(binary: str, env: Optional[dict] = None, cache_dir: Optional[Path] = None,
             aliases: Optional[dict] = None) -> Optional[HelpInfo]:
    """Cached HelpInfo of a Basalt build, or None when it cannot be queried."""
    if not binary or not os.path.isfile(binary):
        return None
    key = _cache_key(binary)
    if key in _mem_cache:
        return _mem_cache[key]
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"basalt-help-{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            info = with_aliases(HelpInfo(data["entries"], data.get("version", "")), aliases or {})
            _mem_cache[key] = info
            return info
        except Exception:  # noqa: BLE001 - no cache yet / corrupt: re-query
            pass
    _, serve_text = _run([binary, "serve", "--help"], env)
    _, engine_text = _run([binary, "--help"], env)
    rc, flags_text = _run([binary, "--list-flags"], env)
    engine_flags = {w for w in flags_text.split() if w.startswith("--")} if rc == 0 else set()
    entries = merge(parse_help(serve_text, "server") if "usage:" in serve_text else [],
                    parse_help(engine_text, "engine"), engine_flags or None)
    if not entries:
        return None
    _, ver = _run([binary, "--version"], env)
    version = next((ln.strip() for ln in ver.splitlines() if ln.strip()), "")
    info = with_aliases(HelpInfo(entries, version), aliases or {})
    _mem_cache[key] = info
    if path is not None:
        try:
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"key": key, "version": version, "entries": entries}), encoding="utf-8")
            osproc.replace(tmp, path)
        except OSError:
            pass
    return info


# ------------------------------------------------------------------ catalogue

def _p(prefix: str, name: str, ptype: str, default, description: str, options: Optional[list] = None) -> dict:
    return {"name": name, "id": prefix.lstrip("-"), "type": ptype, "default": default,
            "options": options or [], "description": description, "prefix": prefix}


# The flags worth setting on a model served through SMP, by topic. Descriptions
# follow `basalt serve --help` / `basalt --help` (v0.7).
DB: list[dict] = [
    {"name": "🧠 Context & KV cache", "parameters": [
        _p("--max-context", "Max context", "number", "32768",
           "KV/state capacity in tokens (Basalt's default: 8192). SMP shares it across the engine's models, "
           "because Hermes uses one context; -c / --ctx-size are translated to it."),
        _p("--kv", "KV cache type", "select", "int8",
           "KV storage. int8: half of fp16's VRAM. q4_0: 4-bit after a Hadamard rotation, half of int8. "
           "nvfp4: 4-bit E2M1, one card, not with --kv-resident. k8v4: INT8 K + Q4_0 V, not with --kv-resident. "
           "k8v5: experimental, one card. fp8: compressed-attention caches (their default). Each model takes "
           "its own values (docs/models).",
           ["fp16", "int8", "q4_0", "nvfp4", "k8v4", "k8v5", "fp8"]),
        _p("--kv-resident", "KV streaming (cells in VRAM)", "number", "20480",
           "Keep N cells of each QSA layer in VRAM (min 20480) and the whole K/V in pinned RAM; the freed VRAM "
           "goes to expert slots. 0 (default): all of it in VRAM."),
        _p("--no-kv-pool", "Own KV per slot (no pool)", "checkbox", False,
           "Each slot holds its own KV for the whole --max-context, fixed at start: N slots cost N times the "
           "KV cache (needs --max-running 2+). Default: the slots grow from one shared pool."),
        _p("--rope-scaling", "RoPE scaling", "select", "yarn",
           "Extend the context past the trained one: none, linear or yarn. Default: the model file's rope keys.",
           ["none", "linear", "yarn"]),
        _p("--rope-scale", "RoPE scale factor", "number", "2",
           "The extension factor for linear/yarn (default: the model file's, else 1 = off)."),
        _p("--yarn-orig-ctx", "YaRN original context", "number", "0",
           "The trained context the correction targets (0 = the model's)."),
    ]},
    {"name": "🎮 GPUs & VRAM", "parameters": [
        _p("--gpu", "GPUs", "text", "0",
           "The GPUs to use, as nvidia-smi numbers them: 0, a list whose first is the main card (0,1) or all. "
           "Default: GPU 0 alone. Two or more need --gpu-mode. A model SMP pins to one GPU gets --gpu N."),
        _p("--gpu-mode", "Multi-GPU mode", "select", "peer",
           "What the GPUs do together, required with two or more: peer (the main card runs every layer, the "
           "others help), split (the layers are divided), tensor, or pool (one replica per GPU).",
           ["peer", "split", "tensor", "pool"]),
        _p("--gpu-share", "GPU shares", "text", "3,1",
           "The cards' relative shares, one positive number per card in the order of --gpu. SMP uses them to "
           "check each card's free VRAM."),
        _p("--expert-cache", "Expert cache", "text", "auto",
           "Keep N expert blobs resident in VRAM and compute their rows on the GPU. auto = as many as fit in "
           "the VRAM left after the weights, the session and --vram-reserve-mib."),
        _p("--vram-reserve-mib", "VRAM reserve (MiB)", "number", "1024",
           "VRAM left free on the main GPU for graphs, scratch and the head when --expert-cache auto sizes the "
           "tier. Unset, each model leaves its own spare."),
        _p("--min-free-vram-mib", "Min free VRAM to load (MiB)", "number", "2048",
           "Load an unloaded model only when this much VRAM is free, else answer 503."),
        _p("--vram-elastic", "Elastic VRAM", "checkbox", False,
           "The expert cache in segments, so POST /v1/vram can give VRAM back to other programs between "
           "requests and take it back later."),
        _p("--peer-reserve-mib", "Peer card reserve (MiB)", "number", "600",
           "VRAM the peer tier leaves free on its card (default 600)."),
    ]},
    {"name": "🧮 Experts & RAM (MoE)", "parameters": [
        _p("--resident-budget-gib", "Resident experts budget (GiB)", "number", "32",
           "The resident mode with at most N GiB of experts in RAM, hottest first (auto when not set: what "
           "fits). A budget that leaves less than the RAM floor free is refused."),
        _p("--mmap-experts", "mmap experts", "checkbox", False,
           "Opt out of the default resident RAM copy, back to a file mapping (speed depends on the OS page cache)."),
        _p("--ram-reserve-mib", "RAM reserve (MiB)", "number", "2048",
           "RAM left free for the rest of the system (default 2048; 0 = keep nothing, guard off)."),
        _p("--pool-workers", "CPU pool workers", "number", "8",
           "CPU expert pool worker count. Auto when not set: every physical core except the host loop's."),
        _p("--pool-affinity", "CPU pool affinity", "select", "auto",
           "Which cores size the worker pool: all, auto (hybrid CPUs: P-cores minus the host's plus half the "
           "E-cores) or p-cores.", ["auto", "all", "p-cores"]),
        _p("--prefill", "Prefill chunk", "text", "auto",
           "Batched prompt processing in chunks of N tokens. auto = the fewest equal chunks of at most 16384 "
           "tokens; auto:N sets the ceiling (8192, 16384, 32768)."),
        _p("--prefill-cpu-share", "Prefill CPU share", "number", "0.6",
           "Share of the streamed prompt experts the CPU computes, 0 to 1 (default 0.6; 0 = the GPU streams them all)."),
        _p("--adapt-swaps", "Adaptive swaps per round", "number", "96",
           "Most experts a round swaps into the main GPU (default 96; 0 = off)."),
        _p("--expert-profile-save", "Save expert profile to", "text", "",
           "Save what the adaptive tier learned as a profile at this path (on quit and every few minutes); a "
           "start with the file already there places it instead of the engine's."),
    ]},
    {"name": "🚦 Concurrency & lifecycle", "parameters": [
        _p("--max-running", "Parallel requests", "number", "4",
           "The most requests that run at once, 1..64 (default 1); the rest queue. Sized at start, so more "
           "costs more memory. A model of one slot refuses it."),
        _p("--idle-sleep", "Sleep when idle (s)", "number", "600",
           "Put the model to sleep after this many seconds without requests: its VRAM is freed, its RAM copy "
           "and conversations stay, and the next request wakes it in a few seconds (Linux)."),
        _p("--idle-unload", "Unload when idle (s)", "number", "1800",
           "Unload the model after this many seconds without requests; the next request loads it again. "
           "Under SMP prefer --idle-sleep: an unloaded model reports loaded=false on /health."),
        _p("--fit-max-tokens", "Fit max_tokens to context", "checkbox", False,
           "Clamp max_tokens to the remaining context instead of rejecting the request with 400."),
        _p("--stall-seconds", "Stall restart (s)", "number", "60",
           "End the engine when a request's heartbeat stops for N s and restart it (default 60, 0 = never)."),
    ]},
    {"name": "💾 Conversation cache", "parameters": [
        _p("--prompt-cache", "Prompt checkpoints", "number", "6",
           "Keep N conversation checkpoints between requests (default 6, ~118 MB of RAM each; 0 = off)."),
        _p("--checkpoint-pool-mib", "Checkpoint pool (MiB)", "number", "4096",
           "Page-locked RAM every slot's checkpoints share, held from the start (default 4096)."),
        _p("--conversation-cache-mib", "Parked conversations RAM (MiB)", "number", "8192",
           "RAM budget for parked conversations (default 0 = off)."),
        _p("--conversation-cache-slots", "Parked conversations", "number", "4",
           "At most N parked conversations (default 4)."),
        _p("--conversation-cache-disk-mib", "Conversations on disk (MiB)", "number", "65536",
           "Park conversations on disk, at most N MiB, and read them back when a prompt starts with one, also "
           "after a restart (default 0 = off)."),
        _p("--conversation-cache-dir", "Disk cache folder", "text", "",
           "The disk tier's folder (default when the server starts the engine: the model cache folder)."),
        _p("--conversation-cache-eviction", "Cache eviction", "select", "lru",
           "Which parked conversation leaves the RAM cache first: lru (the oldest) or value (the least "
           "expected prefill saved per MiB).", ["lru", "value"]),
    ]},
    {"name": "⚡ Speculative decoding", "parameters": [
        _p("--spec", "Speculative window", "number", "8",
           "Verify windows of at most N tokens (0 or 1 = no speculation; default: the pack's drafter decides)."),
        _p("--drafter", "Drafter", "select", "dmtp",
           "A pack with an MTP and a block drafter: dmtp (default on one card), dflash2 (not with a layer "
           "split) or mtp (default with several cards).", ["dmtp", "dflash2", "mtp"]),
        _p("--suffix-draft", "Suffix draft", "number", "3",
           "Prompt lookup: draft from an earlier repeat of the last N+ tokens (default 3; 0 = MTP only)."),
        _p("--draft-experts", "Draft experts", "select", "32",
           "A DSpark drafter keeps each stage's N most routed experts (default 32; 0 = all).",
           ["32", "64", "96", "128", "0"]),
        _p("--relaxed-drafting", "Relaxed drafting (lossy)", "number", "0.5",
           "Sampled requests keep a draft the target gives probability >= P: faster, but NOT the exact "
           "sampling distribution. Default off."),
        _p("--route-tail-skip", "Route tail skip (lossy)", "number", "",
           "MoE: drop a routed expert no GPU holds when it ranks R or lower. Faster, LESS ACCURATE. Default off."),
        _p("--route-prior", "Route prior (lossy)", "number", "0.5",
           "MoE: route as if each expert a GPU holds had LAMBDA added to its logit. Faster, LESS ACCURATE."),
    ]},
    {"name": "🎲 Sampling defaults", "parameters": [
        _p("--temperature", "Temperature", "number", "0.7",
           "Default temperature for requests that leave it out, over the model file's (0 = greedy). Also "
           "editable in the Parameters card (SMP writes it as --temp)."),
        _p("--top-p", "Top P", "number", "0.95", "Default top_p: nucleus cutoff, 0 < value <= 1 (1 = off)."),
        _p("--top-k", "Top K", "number", "40", "Default top_k: keep the K likeliest tokens (0 = off)."),
        _p("--min-p", "Min P", "number", "0.05", "Default min_p, 0..1 (0 = off)."),
        _p("--presence-penalty", "Presence penalty", "number", "0.0",
           "Default presence_penalty: flat penalty on a token seen in the window."),
        _p("--frequency-penalty", "Frequency penalty", "number", "0.0",
           "Default frequency_penalty: penalty growing with how often a token was seen."),
        _p("--repetition-penalty", "Repetition penalty", "number", "1.05",
           "Default repetition_penalty: multiplicative penalty on seen tokens, > 0 (1 = off). SMP writes it "
           "as --repeat-penalty."),
        _p("--penalty-last-n", "Penalty window", "number", "64",
           "The window the penalties look back over, in tokens (at most 4096)."),
        _p("--seed", "Seed", "number", "42", "Default seed: fix the random draw."),
        _p("--more-samplers", "More samplers", "select", "on",
           "on: a request may set tfs, typical, top_a, xtc, dynatemp and smoothing (they need top_k 1..64).",
           ["on", "off"]),
        _p("--script-filter", "Script filter", "select", "auto",
           "Suppress cross-lingual script leakage: off (exact), auto (penalty on non-prompt scripts) or "
           "ban-cjk.", ["off", "auto", "ban-cjk"]),
    ]},
    {"name": "💭 Reasoning", "parameters": [
        _p("--reasoning-effort", "Reasoning effort", "select", "medium",
           "Default effort for requests that name none; unset, the model's template decides.",
           ["none", "low", "medium", "high", "xhigh", "max"]),
        _p("--reasoning-budget-tokens", "Thinking budget", "number", "8192",
           "Default thinking budget (0 = none): at the budget the thinking is closed and the answer starts."),
        _p("--thinking-loop-tokens", "Thinking loop guard", "number", "256",
           "End the thinking when it repeats one token this many times in a row (0 = never)."),
        _p("--thinking-max-codeblocks", "Thinking code blocks", "number", "6",
           "End the thinking once it completes N fenced code blocks (0 = off; 6-8 stops draft-rewrite loops)."),
        _p("--answer-room", "Answer room", "text", "auto",
           "Output tokens kept for closing the thinking and the answer: auto or a number of tokens."),
        _p("--force-call-on-reopen", "Force call on reopen", "checkbox", False,
           "When tools are offered and the model opens a second thinking block before acting, force a call."),
    ]},
    {"name": "🖼️ Vision", "parameters": [
        _p("--vision", "Vision", "text", "dynamic",
           "Image input from the .basalt file (no mmproj): off (default), dynamic (inside the engine, no "
           "standing VRAM), cpu, or a GPU number for the encoder sidecar."),
        _p("--media-cache", "Media cache", "checkbox", False,
           "Reuse in-memory image embeddings with --vision dynamic."),
        _p("--video-max-tokens", "Video token budget", "number", "8192",
           "The most image tokens one video may take over all its frames (64..262144)."),
        _p("--image-dir", "Allowed image folder", "text", "",
           "Let requests from other machines name image files under this directory (repeatable)."),
    ]},
    {"name": "🌐 Server & API", "parameters": [
        _p("--no-grammar", "No grammar enforcement", "checkbox", False,
           "Do not hold tool calls and JSON response formats to a grammar (on by default)."),
        _p("--gbnf-grammar", "GBNF grammars", "select", "on",
           "on: a request may hold its text to its own GBNF grammar or JSON schema.", ["on", "off"]),
        _p("--max-payload-mib", "Max request body (MiB)", "number", "256",
           "The largest request body the server reads (default 256)."),
        _p("--cors-origin", "CORS origin", "text", "",
           "Let web pages from this origin use /v1/* (repeatable)."),
        _p("--totals-file", "Totals file", "text", "",
           "File for persistent token counts ('none' disables)."),
        _p("--debug", "Debug log", "checkbox", False,
           "Log one line per request and the raw model text after each reply."),
        _p("--request-lines", "Request lines", "checkbox", False,
           "Echo the engine's per-request summary on stdout (it lands in SMP's engine log)."),
    ]},
]

# Never offered: SMP sets them, they break the swap, or they belong to
# `basalt generate`, tests and diagnostics.
NOT_BROWSABLE = {
    "-h", "--help", "--version", "--list-flags", "--model", "--config", "--alias", "--host", "--port",
    "--engine-bin", "--mock-engine", "--script", "--tokenizer", "--open", "--serve", "--lazy",
    "--api-key", "--api-key-file", "--model-cache-mib", "--tokens", "--tokens-file", "--max-new",
    "--greedy", "--gpu-plan", "--no-capture", "--stop-eos", "--eos-ids", "--turn-token", "--tail-role-token",
    "--vision-external", "--image", "--image-at", "--image-pad-id", "--graph-only", "--gpu-only-full",
    "--stage-timing", "--stats", "--gpu-stages", "--force-zero-doorbell", "--spec-oracle", "--spec-corrupt",
    "--ppl-base", "--ppl-out", "--prefill-until", "--exp", "--grammar", "--kv-pool",
}
_NOT_BROWSABLE_PREFIX = ("--dump-", "--diag-", "--ple-")


def _extra_rows(info: HelpInfo, known: set[str]) -> list[dict]:
    rows = []
    for e in info.entries:
        flags = e["flags"]
        if (set(flags) & (known | NOT_BROWSABLE) or any(f.startswith(_NOT_BROWSABLE_PREFIX) for f in flags)
                or e["description"].startswith(("MEASURE", "TEST"))):
            continue
        flag = flags[0]
        if e.get("bare"):
            ptype = "text"
        elif not e["placeholder"]:
            ptype = "checkbox"
        elif len(e["options"]) > 1:
            ptype = "select"
        else:
            ptype = "text"
        desc = e["description"]
        if e["placeholder"] and ptype == "text":
            desc = f"Value: {e['placeholder']}. " + desc
        rows.append({"name": flag.lstrip("-").replace("-", " ").capitalize(), "id": flag.lstrip("-"),
                     "type": ptype, "default": False if ptype == "checkbox" else
                     (e["options"][0] if ptype == "select" else ""),
                     "options": e["options"], "description": desc.strip(), "prefix": flag,
                     "section": e["section"], "status": "ok"})
    return rows


def catalog(info: Optional[HelpInfo]) -> dict:
    """The editor's catalogue: the curated groups, each flag's ``status`` = ok |
    unknown (not in this build) | unchecked (no help), plus a group with the
    build's other flags."""
    groups = []
    known: set[str] = set()
    for g in DB:
        params = []
        for p in g["parameters"]:
            prefix = p["prefix"]
            known.add(prefix)
            e = info.entry(prefix) if info else None
            if e:
                known.update(e["flags"])
            status = "unchecked" if info is None else ("ok" if e else "unknown")
            params.append({**p, "status": status, "env": ""})
        groups.append({"name": g["name"], "parameters": params})
    if info is not None:
        extra = _extra_rows(info, known)
        if extra:
            groups.append({"name": t("🔎 Detectado en tu build", "🔎 Detected in your build"), "parameters": extra})
    return {"groups": groups, "version": info.version if info else "",
            "help_available": info is not None,
            "count": sum(len(g["parameters"]) for g in groups)}


# ------------------------------------------------------------------ fixes

# Server switches the engine also spells `--flag on|off`: the server parses the
# name first and takes no value, so `--kv-pool off` would leave a stray `off`.
_SWITCHES = {"--kv-pool": ("--kv-pool", "--no-kv-pool"), "--grammar": ("--grammar", "--no-grammar")}
_ON = {"on", "true", "1", "yes", "enabled"}
_OFF = {"off", "false", "0", "no", "disabled"}


def fix_rows(rows: list[dict], info: Optional[HelpInfo]) -> tuple[list[dict], list[str]]:
    """`--kv-pool off` -> `--no-kv-pool`, `--grammar on` -> `--grammar`; flags
    from llama.cpp that Basalt spells otherwise."""
    notes: list[str] = []
    out = []
    for r in rows:
        k, v = r["key"], r.get("value")
        low = str(v).strip().lower() if v is not None else None
        if k in _SWITCHES and low in (_ON | _OFF):
            nk = _SWITCHES[k][0 if low in _ON else 1]
            notes.append(f"'{k} {v}' → switch '{nk}'")
            out.append({"key": nk, "value": None})
            continue
        if k == "--vision" and (v is None or str(v).strip() == ""):   # the server refuses a bare --vision
            notes.append(t("'--vision' sin modo → '--vision dynamic'", "'--vision' without a mode → '--vision dynamic'"))
            out.append({"key": "--vision", "value": "dynamic"})
            continue
        if k in _LLAMA_SPELLING and (info is None or not info.known(k)):
            nk = _LLAMA_SPELLING[k]
            notes.append(t(f"'{k}' es de llama.cpp; en Basalt es '{nk}'", f"'{k}' is llama.cpp's; Basalt spells it '{nk}'"))
            out.append({"key": nk, "value": v})
            continue
        out.append(r)
    return out, notes


# llama.cpp flags with a Basalt equivalent (only applied when the build rejects them)
_LLAMA_SPELLING = {"-np": "--max-running", "--parallel": "--max-running", "-s": "--seed"}


# ------------------------------------------------------------------ --config import

# Same rules as Basalt's serve/config.py (load_config_file / option_words /
# engine_words): keys are flags without the dashes; true = the switch, false =
# nothing (or --no-x for the server's negatable switches), a list = several
# values (gpu / gpu-share: one comma list; repeatable options: the flag again).
_NEGATABLE = {"kv-pool", "grammar"}
_REPEATABLE = {"image-dir", "image-url-host", "cors-origin", "allowed-host"}
_JOINED = {"gpu", "gpu-share"}
_SMP_SETS = {"host", "port", "model", "alias", "config", "engine-bin"}


def looks_like_config(text: str) -> bool:
    s = (text or "").lstrip()
    return s.startswith("{") and '"models"' in s


def _config_name(key) -> str:
    return str(key).strip().lower().replace("_", "-").removeprefix("--")


def _words(name: str, value) -> list[str]:
    flag = "--" + name
    if isinstance(value, bool):
        return [flag] if value else ([f"--no-{name}"] if name in _NEGATABLE else [])
    if isinstance(value, list):
        if name in _JOINED:
            return [flag, ",".join(str(x) for x in value)]
        if name in _REPEATABLE:
            return [w for x in value for w in (flag, str(x))]
        return [flag, *(str(x) for x in value)]
    if value is None or (isinstance(value, (dict,))):
        raise ValueError(t(f"{name}: valor no admitido {json.dumps(value)}", f"{name}: unsupported value {json.dumps(value)}"))
    return [flag, str(value)]


def parse_config(text: str, prefer: str = "") -> dict:
    """A Basalt --config JSON (v2) -> the editor's import result for ONE model:
    {bin, gguf, mmproj, env, args, host, port, name, notes}. The model is the
    entry whose alias is `prefer`, else the first; its keys win over "engine".
    ValueError for a file Basalt would not read either."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(t(f"JSON no válido: {e}", f"invalid JSON: {e}")) from None
    if not isinstance(raw, dict):
        raise ValueError(t("la config debe ser un objeto JSON", "the config must be a JSON object"))
    version = raw.get("version", 2)
    if version != 2 or "models" not in raw:
        raise ValueError(t("Basalt necesita una config v2 (\"version\": 2 y \"models\"); migra con "
                           "tools/migrations/config_v1_to_v2.py",
                           "Basalt needs a v2 config (\"version\": 2 and \"models\"); migrate it with "
                           "tools/migrations/config_v1_to_v2.py"))
    server, shared, entries = raw.get("server") or {}, raw.get("engine") or {}, raw.get("models")
    if not isinstance(entries, list) or not entries or not all(isinstance(e, dict) for e in entries):
        raise ValueError(t('"models" debe ser una lista de {"model": FICHERO, ...}',
                           '"models" must be a list of {"model": FILE, ...}'))
    if not isinstance(server, dict) or not isinstance(shared, dict):
        raise ValueError(t('"server" y "engine" deben ser objetos', '"server" and "engine" must be objects'))
    notes: list[str] = []
    aliases = [str(e.get("alias") or "") for e in entries]
    idx = aliases.index(prefer) if prefer and prefer in aliases else 0
    entry = entries[idx]
    if len(entries) > 1:
        others = [a or os.path.basename(str(e.get("model") or "?")) for i, (a, e) in enumerate(zip(aliases, entries))
                  if i != idx]
        notes.append(t(f"la config tiene {len(entries)} modelos; se importa '{aliases[idx] or idx}' "
                       f"(otros: {', '.join(others)}; pon su alias como nombre e importa de nuevo)",
                       f"the config has {len(entries)} models; importing '{aliases[idx] or idx}' "
                       f"(others: {', '.join(others)}; set its alias as the name and import again)"))
    model = str(entry.get("model") or "").strip()
    if not model:
        raise ValueError(t('el modelo no tiene "model" (el fichero .basalt)', 'the model has no "model" (the .basalt file)'))
    model = os.path.expanduser(model)
    # win32: '/m/x.basalt' is drive-relative (not isabs), not relative to the config file
    if not (os.path.isabs(model) or model.startswith(("/", "\\"))):
        notes.append(t(f"'{model}' es relativo al fichero de config: revisa la ruta",
                       f"'{model}' is relative to the config file: check the path"))
    out = {"bin": "", "gguf": model, "mmproj": "", "env": {}, "host": None, "port": None,
           "name": str(entry.get("alias") or "").strip(), "notes": notes}
    merged: dict = {}
    for section in (server, shared, entry):   # later wins, like Basalt (model entry > engine)
        for key, value in section.items():
            name = _config_name(key)
            if name.startswith("api-key"):
                raise ValueError(t("api-key no va en la config (Basalt lo rechaza)", "api-key can't be in a config (Basalt refuses it)"))
            merged.pop(name, None)
            merged[name] = value
    args: list[str] = []
    for name, value in merged.items():
        if name in ("host", "port"):
            out[name] = value
            continue
        if name in _SMP_SETS:
            continue
        args += _words(name, value)
    out["args"] = args
    return out
