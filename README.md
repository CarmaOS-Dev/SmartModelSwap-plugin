# Smart-Model-Swap 🐉

Run a **big** and a **small** local LLM on one rig and let the agent switch between them by task:

- the small one for quick or voice chat, and to free VRAM for GPU jobs such as ComfyUI;
- the big one for deep work.

Swaps run in the background without cutting the agent's reply. The plugin checks per-GPU VRAM before loading a model and brings the big model back on its own when idle.

![Dashboard tab](docs/screenshots/dashboard.png)

**Requirements**
- Linux, WSL2 or native Windows, with an NVIDIA GPU and `nvidia-smi` (Windows: see [INSTALL.md](INSTALL.md#windows)).
- A built [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`.
- GGUF models on disk.
- Optional (Linux): a systemd user session, so the engine runs in its own transient scope and survives gateway restarts.

**SmartModelProvider (SMP)** is the engine manager inside the plugin. It launches
the inference engine you picked and manages the models on it — no systemd unit.
The engine only has to be installed already; SMP needs its path and endpoint.
Each model's launch line is editable from the UI, in the style of
[Llamacpp-Model-Launcher](https://github.com/Kaspur2012/Llamacpp-Model-Launcher).

Built for the [Hermes Agent Plugin Hackathon](https://nousresearch.com/blog/hermes-agent-plugin-hackathon) (Nov 2026).

## Why

Big brain = slow for small tasks, and it eats VRAM you need for image generation.
Smart-Model-Swap cuts the swap from a 13-minute manual ritual to one tool call:

1. `sms_plan` — "ComfyUI needs ~6 GiB free" → recommends the right model.
2. `sms_swap model=qwen dry_run=true` → validates files, VRAM fit, runner liveness.
3. `sms_swap model=qwen` → grace countdown (10 s) so the agent finishes its turn, then a
   detached runner stops the model, settles VRAM, loads the target, health-checks.
4. `sms_restore` → brain back (SMP relaunches the primary with its own command line).

When the Hermes gateway starts, SMP loads the primary model by itself
(`autostart_primary`), replacing a smaller model that was left serving.

Zero dependencies beyond the Python standard library.

## Tools

| Tool | What it does |
|---|---|
| `sms_status` | Swap state machine, current model, per-GPU VRAM, ComfyUI status, last result |
| `sms_plan` | VRAM-budget recommendation across the model registry |
| `sms_swap` | Background hot-swap with grace + preflight (`dry_run` supported; `gpu=N` loads the model whole on one GPU) |
| `sms_restore` | Restore the primary model (SMP relaunches it) |

Slash: `/swap qwen [dry]`, `/swap restore [dry]`, `/swap plan 6`, `/swap status`.
CLI (`hermes sms …`):

| Command | What it does |
|---|---|
| `status` | Swap state, engine, per-GPU VRAM, current model, ComfyUI |
| `plan [--needed-free-gb N] [--task T] [--any-gpu]` | Recommend a model for a VRAM budget |
| `swap <model> [--dry-run] [--force] [--gpu N] [--wait] [--timeout S]` | Hot-swap to a model; `--gpu N` loads it whole on that GPU |
| `restore [--dry-run] [--force] [--wait] [--timeout S]` | Restore the primary model |
| `check [model] [--wait N]` | Release gate: may this model (default: the primary) load now? |
| `wait [--target model] [--timeout S]` | Block until no swap/restore/start is in flight |
| `start` | Load the primary now if nothing is serving |
| `stop [--graceful]` | Unload the model; `--graceful` adds the grace countdown and drain of a swap |
| `cmd <model>` | Print the exact launch command of a model |
| `job-layout [--mode M] [--task-gpu N] [--model M] [--plain]` | Where the LLM and a GPU job go (used by `gpu_job.sh auto`) |
| `after-job [--prefer model] [--timeout S]` | End of a GPU job: keep or load the model that answers (used by `gpu_job.sh`) |
| `provider status\|install\|remove` | The optional model-provider half |

- `--wait` blocks until the runner finishes and exits 0 only if the requested model is serving. It is
  meant for **scripts** such as `gpu_job.sh`. If another swap is running, it waits for that one and then
  asks again. `hermes sms wait` waits for a swap that is already running.
- **`--timeout` defaults to the swap budget**: the worst case of that swap, computed from the settings
  (see [Timeouts](#timeouts)). A wait that times out does not cancel anything; the swap goes on.
- **The agent never runs these in a foreground terminal.** The guard blocks foreground
  `swap/restore --wait`, `wait`, `after-job` and `stop --graceful`. The agent calls `sms_swap` /
  `sms_restore` as the last tool of its turn instead.
- A swap or restore to the model that is **already serving** is a no-op (`"skipped"`). Use `--force` to
  reload it anyway, e.g. after editing its flags.
- **Release gate.** A model is loaded only when every GPU it uses has room for its share.
  - The share is measured on each load and kept in `cache/smart-model-swap/vram_profile.json`. Until a
    model has been measured, it is estimated from `min_free_vram_gb` and `-ts`/`--device`/`-sm`.
  - **Basalt models** (with `--expert-cache auto`, the default) fill the free VRAM with their expert cache,
    so what a load took only says what was free then. The gate asks Basalt instead (`basalt --gpu-plan`, the
    start's own sizing) for what a start needs on each card: weights, KV, workspace and reserve. Experts
    that do not fit stay in RAM. The result is cached per build, pack and flags, and the source reads
    `planned`. The measured share is still what the model takes, and it sets the room left to other GPU
    work (`sms_plan`). Before an idle restore of such a model, an idle ComfyUI is asked to free its VRAM.
  - The preflight refuses a swap or restore while other heavy GPU processes (ComfyUI, …) hold that VRAM,
    without cutting the current model.
  - After stopping the current model, the runner waits up to `release_wait_s` (default 120). If the VRAM
    is not released, it reloads the previous model (or the smallest one that fits) instead of the target.
  - `hermes sms check [model] [--wait N]` runs the same gate from scripts. `sms_status` lists
    `gpu_holders`.
- **Bundled skill.** The agent's big-vs-small routing rules ship with the plugin as
  `skill_view("smart-model-swap:smart-model-routing")` (`skills/smart-model-routing/`). It includes
  `templates/gpu_job.sh`, which frees VRAM, runs a job and always leaves a model serving (the small one by default). Plugin skills are not listed in the
  system prompt; the tool descriptions and hints point the agent to it.

## Engines

| Engine | State | What SMP does |
|---|---|---|
| llama.cpp (`llama-server`) | **managed** | Builds the argv, spawns it, health / drain / identity checks, stops it by signal |
| LM Studio | **managed (beta)** | Loads and unloads models with its `lms` CLI (also `lms.exe` from WSL); never spawns or signals a process |
| Basalt | **managed (beta)** | Spawns `basalt serve <model.basalt>` per model (NVIDIA Blackwell only), health / drain / identity checks, stops it by signal |
| Ollama | 🚧 under construction | Detection only: health + model list on its endpoint |
| vLLM | 🚧 under construction | Detection only |

Engines have one of two lifecycles:
- **process** (llama.cpp, Basalt): one server process per model, which SMP spawns in its own scope and stops by signal.
- **daemon** (LM Studio): a resident server. SMP asks it to load and unload models; the swap logic around it
  (grace, drain, release gate, VRAM profile, fallback, watcher) is the same.

### LM Studio (beta)

- **Engine:** `engines.lmstudio` → `bin` is the `lms` CLI. Empty means it is found on `PATH`, in
  `~/.lmstudio/bin`, or in `/mnt/c/Users/*/.lmstudio/bin/lms.exe` on WSL. `port` defaults to 1234. If the server
  is not running, SMP starts it with `lms server start`.
- **Models:**
  - A model sets `"engine": "lmstudio"` and `"model_key"`: the exact key from `lms ls`. There is no `gguf`.
  - Its `args` are `lms load` options: `-c`, `--gpu max|off|0..1`, `--parallel`, `--ttl`, speculative decoding.
  - It is served under its registry name (`--identifier`), so the identity check and Hermes see the same id.
- **Safety:**
  - `lms load` matches keys loosely and would load *another* model for an unknown key. SMP only loads an exact,
    known key, and the validation (`lms load … --estimate-only`, nothing loads) rejects a key that resolves to
    another model.
  - With LM Studio active, the guard blocks `lms load` / `lms unload` run by hand.
- **Limits:**
  - LM Studio exposes no in-flight or token counters. Before a swap, the drain waits until the agent's last LLM
    call is `max(drain_quiet_s, 30 s)` old (up to `drain_max_s`).
  - The idle restore counts the agent's LLM calls (`pre_llm_call`) as activity. Requests from other clients
    (the LM Studio app itself) are not seen.
  - A model unloaded behind SMP's back (the LM Studio UI, a TTL) is treated like a crash: the watcher loads one
    again.

### Basalt (beta)

- **Engine:** `engines.basalt` → `bin` is `bin/basalt` of a Basalt build (default `~/basalt/bin/basalt`; a
  checkout folder also works). `port` defaults to 8090, so it does not collide with llama.cpp's 8080 (SMP always
  passes `--port`).
- **Models:**
  - A model sets `"engine": "basalt"` and puts its `.basalt` file in `gguf` (the model-file field).
  - Its `args` are Basalt flags: `--kv int8`, `--max-running 4`, `--gpu 0,1 --gpu-mode peer`, `--vision dynamic`…
  - SMP adds `serve <file> --host --port --alias <name>`, so the identity check and Hermes see the registry name.
  - The flags SMP edits keep their llama.cpp spelling and are rewritten at launch: `-c` → `--max-context`,
    `--temp` → `--temperature`, `--repeat-penalty` → `--repetition-penalty`.
  - A model pinned to one GPU gets `--gpu N` (nvidia-smi numbering); `--gpu-mode`/`--gpu-share` are dropped.
- **Probes:** ready = `/health` reports `loaded` (and not `loading`); in-flight and activity come from
  `/metrics?format=prometheus` (`basalt_requests_running` + `_waiting`, token counters).
- **Editor:** choosing Basalt as a model's engine switches the form: a `.basalt` file field (the extension is
  checked on save), no mmproj field (vision comes from the file: `--vision dynamic|cpu|GPU`), Basalt examples
  for the binary, environment and import line, and `--max-context`
  counts as the shared context. The parameter catalog lists Basalt's own flags by topic (context and KV, GPUs,
  experts and RAM, concurrency, conversation cache, speculative decoding, sampling, reasoning, vision, server),
  checked against the build (`basalt serve --help`, `basalt --help`, `basalt --list-flags`; cached per binary),
  plus the build's other flags. The preview flags unknown ones and suggests fixes (`--kv-pool off` →
  `--no-kv-pool`, `-np` → `--max-running`).
- **Import:** the editor's import box takes a `basalt serve <file> ...` line or a whole `basalt_config.json`
  (v2). From a config it takes one model (the entry whose `alias` is the draft's name, else the first): its
  `model` fills the file field, its `alias` the name when empty, and its keys plus the `engine` section become
  rows with Basalt's own rules (`true` = the switch, `false` = nothing or `--no-kv-pool`/`--no-grammar`, a
  list = several values, the model entry wins). `server.host`/`port` are SMP's and ignored. Pasting a config
  with another engine selected switches the model to Basalt.
- **Server Python:** `basalt serve` runs a Python server. SMP passes `--python` explicitly, because the
  gateway's `PATH` starts with Hermes' own Python, which lacks the server's requirements: `engines.basalt.python`
  if set, else the checkout's `.venv/bin/python` (create it: `python3 -m venv ~/basalt/.venv &&
  ~/basalt/.venv/bin/pip install -r ~/basalt/requirements.txt`), else the first `python3` with `jinja2`. With
  none, validation fails before a swap cuts the current model.
- **Limits:** `basalt serve` has no parse-only mode, so validation is static: the binary, the `.basalt` file,
  `--gpu`/`--gpu-mode`, `--peer-exclusive` (needs `--gpu-mode peer` with two cards), the server's Python,
  and `--lazy` (refused: the model would not load until the first request, so SMP's
  readiness check never passes). `--alias` and `--config` are set by SMP and dropped on save.

- **One active engine at a time.** A swap may cross engines (a llama.cpp model to a Basalt one): the runner
  stops the current model on the active engine, makes the target's engine active (registry + provider
  catalog) and starts it; a fallback to a model of the old engine switches back the same way. Hermes calls ONE
  URL (`model.base_url` in its config wins over the provider's), so the preflight requires both engines on the
  same host:port: give Basalt the port llama.cpp uses (only one of them runs at a time).

Engines are configured in the **Engines** card of both UIs (or in `models.json` →
`engines`). For llama.cpp, set the binary (a file, or the folder that holds
`llama-server`), host, port, environment, and the common args every model gets.
SMP adds `-m <gguf> --host <host> --port <port>` itself, so these never belong in a
model's args. Only a managed engine can be the active one.

## Model registry (`models.json`, v2)

```json
{ "version": 2,
  "engines": { "llamacpp": { "bin": "…/llama-server", "host": "127.0.0.1", "port": 8080,
                             "env": {"CUDA_VISIBLE_DEVICES": "0,1"}, "common_args": ["-ngl", "99", "…"] },
               "ollama": {"host": "127.0.0.1", "port": 11434}, "…": {} },
  "active_engine": "llamacpp",
  "models": [ { "name": "qwen", "engine": "llamacpp", "gguf": "…", "mmproj": "…",
                "args": ["-c", "65536", "--temp", "1.0", "…"], "env": {}, "bin": "",
                "min_free_vram_gb": 7.0, "load_timeout_s": 300 } ] }
```

The launch line is `bin -m gguf --host H --port P <common_args> <model args>`, with
the active preset applied on top. Use `hermes sms cmd <model>` to print it. A per-model
`bin` overrides the engine's binary (for example a CUDA build vs a Vulkan build), and a
per-model `env` adds variables. Point `models_file` at your own JSON to override.

**Migration from 0.2:** a v1 file is migrated on first load and the original is kept as
`models.json.bak-v1`. The migration does the following:
- `start_mode` is removed.
- `common_args` and `--host`/`--port` move to `engines.llamacpp`.
- `llama_bin` and `base_url` are read once from the old settings.
- The old servers in `ui.json` become engines.
- `Environment=` lines from the old `llama-server.service` become the engine env.

**Model names.**
- Allowed: up to 64 characters of letters (any case, accents included), digits and `. _ - + ( ) [ ] ,`.
  The first character must be a letter or a digit.
- Not allowed:
  - spaces, because `/swap` and the CLI split on them;
  - `/` and `\`, because the name becomes a log file name;
  - `:`, because Hermes uses it to separate provider and model.
- Names are unique **case-insensitively**, and lookups ignore case: `hermes sms swap qwen` finds `Qwen3.5-9B`.
  Shells need quotes around names with `( ) [ ]`.

### Launch-parameter editor

Click **edit** on a model (dashboard tab or desktop pane) to open the editor:
- **Fields:** name, engine, GGUF, mmproj, per-model binary, environment variables, VRAM need and load timeout.
- **Parameters:** one row per flag (value, or a switch) that you can reorder or remove, plus a manual "add".
- **Catalog:** a searchable catalog of parameters with descriptions. It is checked against your build's
  `llama-server --help`, so removed flags are marked and flags your build has but the database lacks are listed under
  "Detectado en tu build".
- **Import a command line:** paste `llama-server -m … --temp 0.7 …` to fill the editor.
- **Validate:** the exact argv is parse-checked with `--version`, so nothing loads. You also get the final command and
  suggested fixes for obsolete or duplicate flags.
- **Model actions:** save, reset, duplicate and delete.

Changes apply the next time the model is loaded.

### Sampling parameters and presets

The quick editor changes six sampling parameters: temperature, top-p, top-k, min-p,
presence penalty and repeat penalty.
- **Save** writes them into the model's `args`.
- **Save as preset** stores them under a name in the model's `presets` and marks it as `active_preset`.

The active preset overrides the base args on the command line the next time the
model is loaded.

LM Studio models replace `gguf`/`mmproj` with `"model_key": "<key from lms ls>"`. The editor shows a key field
with the keys LM Studio knows.

`models.example.json` ships two placeholder entries, `signal` (the big primary, 98 k ctx) and `qwen` (the small
model, same context). Rename them and point them at your own GGUFs.

## SmartModelProvider (optional model-provider half)

The plugin can also expose the registry's models to Hermes as a provider called
**SmartModelProvider** (id `smart-model-provider`), so they show up in `/model`
with their real context window and no `custom_providers` block is needed.

Hermes loads model providers from their own directory, so this half is
installed **only when you ask for it**: the "Install SmartModelProvider" button
in the dashboard tab / desktop pane, or `hermes sms provider install`.

- **What it writes:** `$HERMES_HOME/plugins/model-providers/smart-model-provider/`
  (`__init__.py`, `plugin.yaml`, `catalog.json`, `.sms-managed.json`), copied
  from this plugin's `provider/` folder. Nothing is downloaded.
- **Kept in step:** once installed, the plugin rewrites `catalog.json` when the
  model registry, the primary model or the base URL change. Hermes picks up a
  changed model list after a gateway / serve restart.
- **Not usable alone:** it registers nothing if this plugin is removed.
- **Remove it:** the "remove" action in the UI or `hermes sms provider remove`.
  A directory with that name that the plugin did not create is never touched.
- **No key:** it talks to the active engine's endpoint; set `SMS_BASE_URL` to override.
- **Picking a model in `/model` does not load it.** Loading is still the swap
  (switch, `sms_swap`, `/swap`). The context Hermes uses is read live from the
  server (`/props`), so it follows whichever model is actually loaded.

## Safety model

- **No systemd unit.** SMP spawns the engine itself and stops it by signal: SIGINT to
  the process group it started, then SIGKILL after 25 s. A llama-server SMP did not
  start that holds the engine's port (for example from a terminal) gets the same
  signal on its PID. A port held by a process that is not the engine is never touched.
  There is never a machine-wide `pkill`.
- **Detached from whoever asked** (`isolate_scope`).
  - The runner and the watcher run as transient user **services** (`sms-runner-*.service`). Their parent
    is systemd, not the gateway or the CLI that started the swap.
  - So neither a gateway restart nor a killed command can take a model load down with it. A killed
    command is, for example, a terminal tool timing out on `hermes sms restore --wait`, or a killed
    `gpu_job.sh`.
  - Each model runs in its own transient **scope** (`sms-llm-*.scope`). SMP still starts and stops it
    itself, by signal; systemd only holds the cgroup.
  - Without a user systemd, runners are double-forked into their own session. They survive a killed
    command, but not a gateway restart.
- **Autostart** (`autostart_primary`). This runs only in the `hermes gateway run` process and only
  when no swap is in flight. Start-up always ends on the primary: with nothing on the port it is
  loaded (waiting up to `gpu_wait_s` for the NVIDIA driver and the model file, a WSL mount, which
  replaces the old unit's `ExecStartPre`); a registered non-primary model left serving (for example
  across a gateway restart) is swapped for it through a normal restore. A running `gpu_job.sh` or
  ComfyUI is left alone (the idle restore brings the primary back later), and so is anything on
  the port that is not a registered model.
- **Grace countdown + drain**: the stop happens after `grace_s` (default 10 s) and only once
  the engine has stayed without in-flight requests for `drain_quiet_s` (default 8 s; a turn is a chain of
  requests with short gaps), so the agent's reply is not cut.
- **Preflight**: engine binary, GGUF/mmproj existence, exact argv accepted by the binary, and VRAM
  fit are all checked before anything is touched. `dry_run` works everywhere.
- **Stale runner detection**: each runner records its PID and process start time (a recycled PID is not
  mistaken for it); a dead runner unblocks new swaps, and the watcher resumes its swap (below).
- **Locked state**: `state.json` and `vram_profile.json` are updated under a file lock, so the gateway, the
  CLI, the runner and the watcher never overwrite each other's fields. A state file that does not parse is
  kept as `state.json.corrupt`.
- **VRAM settle**: after a stop we wait until VRAM stops moving before loading.
- **Verified load**: a start only succeeds when `/health` is OK *and* the server reports the
  requested model; a process that dies during load fails immediately with its log tail.
- **Fail-safe / auto-recover**: a model that fails to load, or whose server dies while serving, is replaced by
  another model that fits (the primary first, then from small to big; setting `auto_recover`). A failed swap is
  still reported as failed (`ok: false`, `fallback: <model now serving>`).
- **State and logs:** state lives in `~/.hermes/cache/smart-model-swap/` (`state.json`, runner, per-model and
  GPU-job logs, cached `--help`). The full list is in [INSTALL.md](./INSTALL.md#state-and-logs).
- **One state for every profile.** The machine has one engine, so every Hermes profile with the plugin
  shares the state of the root home (`~/.hermes`, also from `~/.hermes/profiles/<name>`). That covers the
  swap lock, the watcher, the VRAM profile and the GPU-job marker. Settings and the provider half still
  follow the profile. With one state per profile, a profile took another's unload for a crash and loaded a
  model over it.

## GPU jobs (`gpu_job.sh`)

`skills/smart-model-routing/templates/gpu_job.sh <mode> -- <command…>` frees VRAM, runs a GPU job
(ComfyUI, training, …) in the background and always leaves a model serving when it ends.

| Mode | What happens to the LLM during the job |
|---|---|
| `auto` | Applies the mode picked in the UI (setting `gpu_job_mode`). Its default, also `auto`, chooses for the machine: `multi` with 2+ GPUs, otherwise `none`. |
| `none` | Unloaded: all the VRAM goes to the job. |
| `nano` | The small model stays loaded in its normal layout. |
| `multi` | The small model is loaded whole on one GPU and the job gets another (`$SMS_TASK_GPU`). With one GPU it degrades to `none`. |
| `keep` | The loaded model is left alone (light jobs that fit beside it). |

- A mode that is not possible on the machine degrades to `none` and says why. `hermes sms job-layout`
  prints what `auto` will do; `sms_plan` returns it as `gpu_job_auto`.
- `<command…>` is a program and its arguments, not a shell line: a compound job goes in
  `bash -c 'cd /app && venv/bin/python main.py --cuda-device "$SMS_TASK_GPU"'`. Before touching the LLM the
  wrapper checks that the job can start (program on `PATH` or an executable file, not a builtin like `cd`, no
  `.py` run by `bash`, the script exists); otherwise it logs `RESULT job=INVALID — …` and exits 2.
- The log file is written first and stdout second: a job whose terminal went away keeps its whole log.
- **After the job** (setting `after_gpu_job`): `small` (default) delivers the result with the small model
  — the one already loaded, or the smallest that fits after `none` — and the primary returns on demand
  (`sms_restore`) or through the idle restore. `primary` reloads the primary right away.
- The mode selector and the automation settings (`after_gpu_job`, `idle_restore_min`, `auto_recover`,
  `autostart_primary`) are in both UIs: the dashboard card and the Desktop section.

## Automation (what happens without the agent asking)

- **Start-up on the primary** (setting `autostart_primary`, default on). When the gateway starts, the primary
  is loaded. A smaller model left serving (for example across a gateway restart) is swapped for it, unless a
  `gpu_job.sh` or ComfyUI is running; in that case the idle restore brings it back. See the safety model above.
- **Idle restore.** After any swap to a non-primary model, the runner spawns a detached watcher
  (`runner.py idle_watch`, an `sms-runner-idle-*` scope, pid in `cache/smart-model-swap/idle_watch.json`).
  - It restores the primary once the engine has been idle for `idle_restore_min` minutes (default 15; 0 disables).
    Idle means:
    - no tokens processed (`/metrics` counters) and no LLM call from the agent (`pre_llm_call`);
    - no `gpu_job.sh` running (`gpu_job.active` marker);
    - no **work in ComfyUI's queue** (`/queue`). A ComfyUI that is merely open does not stop the clock.
  - It restores only if the release gate passes. If the primary does not fit because an idle ComfyUI still
    caches models in VRAM, ComfyUI is asked to unload them (`POST /free`, setting `comfy_free_on_idle`). It keeps
    running; nothing is killed.
  - The gateway starts a watcher on start-up if a smaller model stays serving (a GPU job is running, or the
    start-up restore was refused).
  - One watcher at a time: it holds `idle_watch.lock` for its whole life.
  - The same watcher runs for every model, the primary included, for auto-recover: if the server dies while
    serving, another model that fits is loaded (setting `auto_recover`). A model that just failed is not
    retried automatically for 30 minutes. A model stopped by a signal from outside SMP is loaded again once.
  - **Interrupted swaps resume.** If a swap's runner dies mid-flight, the watcher relaunches the same swap
    once, without counting it as a model failure. This covers a runner killed together with the command that
    started it (before 0.5.1). If the model came up anyway, only the state is fixed.
- **Guard** (`guard.py`, `pre_tool_call`, setting `guard_tools`). It vetoes `terminal`, `execute_code` and
  `browser_exec` calls that:
  - stop, kill or launch llama-server behind SMP: `systemctl … llama-server`, `pkill`, `kill $(pgrep …)`,
    `~/llama-server.sh`, a hand-launched `llama-server -m`;
  - start ComfyUI while **any** model is loaded or a swap is running, unless they actually run `gpu_job.sh` or
    carry `SMS_ALLOW_GPU=1`;
  - run a blocking `hermes sms` command in the foreground: `swap|restore --wait`, `wait`, `after-job`,
    `stop --graceful` (allowed with `background=true` and `notify=true`);
  - run `gpu_job.sh` in the foreground, or in the background without `notify=true`;
  - put anything after the `gpu_job.sh` command (`&`, `&&`, `;`, `|`): it runs outside the job, and a trailing
    `&` detaches the job from the terminal tool, which reports it finished at once. A compound job goes inside
    `bash -c '…'`;
  - run `gpu_job.sh` from a subagent (its background processes die with it and the completion notice never
    reaches the parent) or from code (`execute_code` / `browser_exec`: foreground, no notice).

  In code, a ComfyUI launch is code that starts a process and runs `main.py` with Python; reading files or
  searching logs is not one. Every segment of the command is checked: mentioning `hermes sms` or `gpu_job.sh` no longer exempts the rest.
  Shell scripts run by the command are scanned too. Read-only commands are never blocked. Blocks are logged to
  `cache/smart-model-swap/guard.log`.
- **Hints** (`hints.py`, `pre_llm_call` + `pre_transcription`). Each hint is throttled to once per 20 min per
  session and kind:
  - a GPU job is requested while the primary is loaded;
  - deep work is requested on the small model (advice: `sms_restore` as the last tool);
  - a voice conversation is detected (2+ transcribed clips in 15 min) on the primary, and not within 10 min of a
    swap;
  - while the small model serves, a one-line status every turn, with its longer guidance once per cooldown.
- **Unloaded on purpose ≠ error** (setting `block_when_unloaded`, independent of `inject_status`). While a
  `gpu_job.sh` holds the GPU, a swap or load is in flight, or an interrupted swap is being resumed, and the engine
  is not serving, a new turn is ended at once by the `pre_llm_call` veto with an explanation, and the user is
  asked to resend. Without this, Hermes retries for minutes and fails with
  `HTTP 503: Loading model`. Turns started while the LLM is down for an unknown reason are left to Hermes' own
  recovery. `gpu_job.sh none` unloads with `hermes sms stop --graceful` (grace + drain, like a swap), and the guard
  refuses a `gpu_job.sh` that is not run in the background with `notify=true` (without it the agent is never
  told the job ended and the result is not delivered).
- **Progress-aware drain.** Before cutting a model, in-flight requests are allowed to finish while they keep
  generating, up to `drain_max_s` (600). A request is cut early only after `drain_timeout_s` (120) without progress.
- **Measured VRAM.** Each load records per-GPU usage. The median of the last 5 loads is kept in
  `vram_profile.json` and drives `sms_plan`, which reasons per GPU and assumes by default a single-GPU task such
  as ComfyUI. It also drives the release gate. The registry's `min_free_vram_gb` is raised to the measurement,
  never lowered.
- **Same context on every model.** Hermes caches one context length per model id, and the provider serves
  every model under the configured one, so the editor and the API enforce one `-c` per engine.
  Saving a model with a new `-c` applies it to every model of that engine; a model saved without `-c` gets the
  shared one. Both UIs show this live under the parameter table, and the save message names the models that changed.
  VRAM measurements are keyed by context, so a context change never mixes old and new numbers.

## Timeouts

| What | Default | Where |
|---|---|---|
| Grace before the cut | 10 s | `grace_s` |
| Drain: quiet window / stall / cap | 8 s / 120 s / 600 s | `drain_quiet_s`, `drain_timeout_s`, `drain_max_s` |
| Stop: SIGINT, then SIGKILL | 25 s | fixed |
| VRAM settle | 90 s | `vram_settle_timeout_s` |
| Release gate (other GPU users) | 120 s | `release_wait_s` |
| Model load | 120 s, per model | `load_timeout_s` in `models.json` |
| **Swap budget** (default for every `--wait`/`--timeout`) | grace + drain cap + 45 s (stop) + settle + release + load + 60 s margin (≈ 22 min for a 420 s load) | `sms_status` → `swap_budget_s` |
| Autostart: GPU driver and model file | 180 s | `gpu_wait_s` |
| Idle restore | 15 min | `idle_restore_min` |
| A failed model is not auto-retried | 30 min | fixed |
| Hints | 20 min per kind; voice not within 10 min of a swap | fixed |
| Hermes terminal tool (foreground) | 180 s default, 600 s max | Hermes: why blocking `hermes sms` commands never run there |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `runner.log`: "killed together with the process that started it … resuming it" | A swap's runner died mid-flight. The watcher relaunches it once; nothing to do. Twice in 30 min → state `failed`; read `runner.log`. |
| Small model stays loaded for hours | `sms_status` → `gpu_holders`/`watcher`. A ComfyUI with work queued pauses the idle clock; no watcher means nobody restores (start one with any swap, or `sms_restore`). |
| `RESULT job=INVALID — … job NOT run` in a `gpu_job_*.log` | The job could not start: program or script not found, a builtin such as `cd` first, a `.py` run by `bash`, or a whole command line passed as one argument. Checked before the LLM is touched (exit 2); fix the command. A compound job goes in `bash -c '…'`. |
| `RESULT free=FAILED — job NOT run` in a `gpu_job_*.log` | The swap before the job failed or another `gpu_job.sh` was running (exit 3). Check `sms_status`; relaunch once `swap.state` is `idle`. |
| `hermes sms start` does nothing | It is the autostart path: it is skipped while `autostart_primary` is off. Use `hermes sms restore`. |
| `gpu_job.active` left behind | Harmless: it holds a PID; a dead PID counts as no job. |
| Guard blocks `hermes sms restore --wait` | By design (see Guard). From the agent: `sms_restore` as the last tool. From a script: run it outside the terminal tool's foreground. |
| `state.json.corrupt` appears | A state file did not parse; it was kept for inspection and a fresh state started. |

Logs: `~/.hermes/cache/smart-model-swap/` (the root home, shared by every profile): `runner.log` (+ `.1`), `llama-<model>.log`,
`gpu_job_*.log` (kept 14 days), `guard.log`, `state.json`, `vram_profile.json`.

## Development

Tests use only the standard library and never load, stop or signal a real model:

```bash
cd ~/.hermes/plugins/smart-model-swap
~/.hermes/tools/python-3.14.9+20261021-linux-x64/bin/python3 -m unittest discover -s tests -v
```

(Any Python ≥ 3.10 works; use the one the gateway runs.) `guard.py`, `hints.py` and `__init__.py` live in the
gateway process: a change needs a gateway restart. `runner.py` and `tools.py` are read again by every new runner.

## Where the UI lives

Hermes has two plugin UI systems, and this plugin ships one for each:

| Host UI | What it loads | Where the plugin shows up |
|---|---|---|
| **Webapp** (the browser UI on `webapp.port`, 9119 by default) and **Hermes Desktop** | `desktop/plugin.js`, copied to `~/.hermes/desktop-plugins/smart-model-swap/` | **Settings → Plugins → Smart-Model-Swap** (all the configuration), **Model Swap** in the sidebar (operations page at `/smart-model-swap`), ⌘K → *Smart-Model-Swap: open the panel*, a compact side pane and a status-bar chip that opens the page |
| Classic `hermes dashboard` | `dashboard/manifest.json` → `dashboard/dist/index.js` (a tab) | The **Model Swap** tab |

Both talk to the same backend, `dashboard/plugin_api.py`, mounted at `/api/plugins/smart-model-swap/`.

In the Webapp and Desktop, each surface has one job:

| Surface | What it holds |
|---|---|
| **Settings → Plugins → Smart-Model-Swap** | *General* (landing page): primary and secondary model, active engine, start-up load, auto-recover, back to the primary when idle, free an idle ComfyUI. Sub-pages: *GPU jobs* (mode, and what answers after the job), *Engines*, *Models* (registry and editor), *Parameters* (sampling and presets), *Provider* (SmartModelProvider), and the host's *Agent settings* (the `plugin.yaml` form). |
| **Model Swap** page | Status, VRAM per GPU, the primary ⇄ secondary switch with *Test swap*, links to each settings page, and the runner log. |
| Side pane | Status, VRAM, the switch and *Open Model Swap*. |
| Status-bar chip | The loaded model or the swap in progress; click to open the page. |

A primary model that is not in the registry is flagged on every surface, with a shortcut to pick another one.

Deep links: `/settings?tab=plugins&plugin=smart-model-swap&ppage=<gpu|engines|models|params|provider>`.

The app's stylesheet is precompiled, so a Tailwind class that no core component uses does nothing in a
plugin. After changing classes in `desktop/plugin.js`, run
`python3 scripts/check_desktop_classes.py desktop/plugin.js <app>/dist-webapp/assets/main-*.css`.

The Webapp does **not** load the classic dashboard tab. If all you see there is a plain settings form
(text fields only, no model list), the desktop half is off:
- A package's desktop half starts **disabled**. Turn it on in **Capabilities → Plugins**.
- Closing the plugin's side pane also turns the plugin off; turn it back on in the same place.
- Settings → Plugins → Smart-Model-Swap then opens the plugin's own pages. The generic form stays as its
  **Agent settings** sub-page, and it has lists for `gpu_job_mode` and `after_gpu_job`.
- The Webapp runs the **copy** in `desktop-plugins/`. After updating the package, refresh it with
  **Capabilities → Plugins → Rescan**. `hermes plugins doctor smart-model-swap` warns when the copy is stale.

## Languages (es / en)

- Both UIs, the dashboard tab and the Desktop / Webapp page, follow the **Hermes language picker**: `es*` shows Spanish, anything else
  shows English. Their strings live in an `I18N = {es, en}` table at the top of `dashboard/dist/index.js` and
  `desktop/plugin.js`.
- Every API call carries `?lang=`, and the backend localizes its messages with `smp.i18n.t("es", "en")`
  (errors, warnings, engine notes). Without `lang` (agent tools, hooks, CLI), messages follow Hermes'
  `display.language`: set `display.language: es` for Spanish; the default is English.
- The parameter catalogue (names and descriptions from the llama.cpp parameter DB) is English in both languages.

## Settings (plugin.yaml → Hermes Desktop settings)

`primary_model`, `autostart_primary`, `gpu_wait_s`, `isolate_scope`, `models_file`,
`nvidia_smi`, `grace_s`, `drain_timeout_s`, `drain_max_s`, `drain_quiet_s`, `release_wait_s`, `idle_restore_min`,
`gpu_job_mode`, `after_gpu_job`, `auto_recover`, `comfy_free_on_idle`,
`vram_settle_mib`, `vram_settle_timeout_s`, `comfy_url`, `inject_status`, `guard_tools`,
`block_when_unloaded`. The engine binary, host and port are now in the
**Engines** card (`models.json` → `engines`). `llama_bin`, `base_url` and
`systemd_unit` are only read once, to migrate a 0.2 install.

`gpu_job_mode`, `after_gpu_job`, `idle_restore_min`, `auto_recover`, `autostart_primary` and
`comfy_free_on_idle` can also be changed from the plugin's own UIs (dashboard card and Desktop / Webapp page); the rest are in the host's settings form (Settings → Plugins → Smart-Model-Swap → Agent settings).

### Coming from the `llama-server` systemd unit

Disable the old unit so it does not race SMP for the port at boot:
`systemctl --user disable --now llama-server`. The unit file and its script can stay as
a backup; SMP never reads or starts them.

## Install

From the plugin catalog:

```bash
hermes plugins install smart-model-swap
hermes plugins enable smart-model-swap
```

Or clone this repository into `~/.hermes/plugins/smart-model-swap` and enable it. On first load the plugin
copies `models.example.json` to `models.json`; then set the engine binary and your models in the dashboard tab
or the Desktop pane.

No `pip install` required — pure standard library. For a full, step-by-step guide see [INSTALL.md](./INSTALL.md).

## Security & disclosures

What the plugin does on your machine, so you can decide before installing:

- **Long-running processes.**
  - It starts `llama-server` itself: in a transient `systemd-run --user --scope` when available, otherwise in its own session.
  - A detached runner per swap, and one watcher for the loaded model (idle restore, auto-recover), as transient
    `systemd-run --user` services when available, otherwise double-forked. They get an allow-listed environment
    (no provider API keys).
  - With `autostart_primary` (default on), the primary model loads, and takes GPU memory, when the gateway starts.
    A smaller model that was left serving is stopped and replaced by it (unless a GPU job or ComfyUI is running).
- **Signals.** It sends SIGINT, then SIGKILL after a timeout, only to the engine process it manages, or to an engine
  process of the same kind holding the engine port. It never touches unrelated processes; a port held by anything
  else is reported, not killed.
- **Shell commands.** `nvidia-smi`, `ss`, `systemctl --user show`, `systemd-run`, and `llama-server --help` /
  `--version` (to build the parameter catalog and validate launch lines). With LM Studio as the active engine,
  its `lms` CLI: `load`, `unload`, `server start|status`, and `load --estimate-only` to validate.
- **Reads outside its folder.**
  - `/proc/<pid>` of other processes, to identify the engine and GPU users.
  - With the guard enabled, the shell scripts a `terminal` command is about to run, to block manual engine management.
  - Your `config.yaml`, through Hermes' public config API.
- **Writes outside its folder.**
  - Its own settings in `config.yaml`, through the public `hermes_cli.config.save_config`.
  - On request only ("install" in the UI or `hermes sms provider install`), a model-provider plugin in
    `~/.hermes/plugins/model-providers/smart-model-provider/`, generated from templates in this repository.
  - State and logs in `~/.hermes/cache/smart-model-swap/`.
- **Agent behaviour.**
  - Adds one-line hints to turns.
  - Can veto `terminal` / `execute_code` calls that would manage the engine by hand.
  - Can end a turn at once, with an explanation, while the LLM is unloaded on purpose.
- **Network.** HTTP only to the endpoints you configure: the engine (default `127.0.0.1:8080`), ComfyUI (default
  `127.0.0.1:8188`: `/system_stats`, `/queue`, and `POST /free` when `comfy_free_on_idle` applies), and the health
  endpoints of the other engines (LM Studio: its REST API `/api/v0/models`). No third-party services.
- **No** telemetry, stored credentials, self-updater or approval bypass.

## License

MIT. The command-line tokenizer, the `--help` introspection and the llama.cpp
parameter database are adapted from
[Llamacpp-Model-Launcher](https://github.com/Kaspur2012/Llamacpp-Model-Launcher)
(MIT, © 2025 Kaspur2012). See `NOTICE`.
