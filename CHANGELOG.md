# Changelog

## Unreleased

**The primary did not come back (2026-12-17..20)**
- **Release gate for Basalt.** A Basalt model with `--expert-cache auto` fills the free VRAM with its expert
  cache. The gate then demanded what the last load took: 14.8 GiB on a 16 GiB card where another program holds
  1-2 GiB. On 2026-12-19 the idle restore waited 5.5 h. The primary only came back when a gateway restart's
  autostart skipped the gate, and it loaded fine then.
  - The gate now asks Basalt what a start needs per card (`basalt --gpu-plan`: weights, KV, workspace and
    reserve), through a new engine hook `start_floor`. Only the engine's memory flags are passed, and a flag
    the build refuses is dropped and the plan retried. The result is cached per build, pack and flags, in
    memory and as `basalt-plan-*.json`; source `planned`, margin 0.25 GiB.
  - `tools.model_start_need` feeds `release_check` and `sms_plan`'s `loadable`. `model_gpu_need` stays the
    footprint, for the room left to other GPU work.
  - No plan (old build, model not covered, fixed `--expert-cache`) keeps the old gate.
  - Before an idle restore of a `planned` primary, an idle ComfyUI is asked to free its VRAM (`/free`).
- **One state for every Hermes profile.** Every profile with the plugin drives the same engine, but each kept
  its own state, locks and watcher. From 2026-12-19 22:23 the `agente_altherian_art` profile ran GPU jobs, and
  the `default` profile logged each of its unloads as "died on its own". `default` then auto-recovered to the
  small model, and both watchers fought over the primary.
  - `tools.state_home()`: the Hermes root home, also from `<root>/profiles/<name>`. `cache_dir()` (state,
    locks, watcher, VRAM profile, logs, `ui.json`, `models.lock`) lives there. `gpu_job.sh` / `gpu_job.py`
    resolve the same folder.
  - Settings and the provider half still follow the profile.
- Tests: `tests/test_restore_primary.py` covers both changes, with a fake `basalt --gpu-plan`, wrappers run
  from a profile, and the gate of 2026-12-19.

**GPU jobs that never ran (2026-12-17..20)**
Seven ComfyUI jobs: every swap worked (small model whole on GPU 0, GPU 1 left free), but no job started.
The wrapper had already moved the LLM for each one.
- **`gpu_job.sh` / `gpu_job.py` check the job before touching the LLM.** The job cannot start if:
  - the program is not found;
  - it is a builtin such as `cd`;
  - a whole command line was passed as ONE argument;
  - a `.py` file is run by `bash`;
  - the script does not exist.

  The wrapper then logs `RESULT job=INVALID — <why>; job NOT run (the LLM was not touched)` and exits 2. It runs
  no swap and no after-job.
- **The log survives a closed stdout.** The terminal that started the job can go away. Then every log line that
  went through `tee` was lost, and the job's output too. `gpu_job.sh` now writes each log line to the file first.
  The stdout copy goes through a subshell, so SIGPIPE does not kill the script, and the job output goes through
  `tee -p`. `gpu_job.py` stops echoing on a broken stdout and keeps logging.
- **Guard: nothing after the gpu_job command.** The guard blocks `&`, `&&`, `||`, `;` and `|` after it; operators
  inside quotes belong to the job. Two of these jobs failed this way:
  - `gpu_job.sh … -- cd X && python main.py` ran only `cd` inside the job;
  - `gpu_job.sh … -- job &` detached the job from the terminal tool, which then reported it finished at once.
- **Guard: no gpu_job from a subagent.** A subagent's background processes are killed when it finishes, and
  their completion notice never reaches the parent. The guard uses Hermes' `delegation_context`, or the
  `HERMES_DELEGATED_CHILD_CONTEXT` variable when that is missing.
- **Guard: `browser_exec` is checked like `execute_code`.** It runs local Python and had been used to start
  ComfyUI.
- **Guard: stricter rules for code.** In code (`execute_code`, `browser_exec`):
  - Running gpu_job is blocked: there it runs in the foreground and nobody is told when it ends.
  - A ComfyUI launch is now code that starts a process AND runs `main.py` with Python. Reading `main.py`,
    `find … -name main.py`, a comment or a `print()` no longer count.
  - Naming `gpu_job.sh` no longer exempts a ComfyUI launch. Searching for its logs is not running it.
- Tests: `tests/test_job_checks.py` covers these cases. It runs both wrappers end to end with a fake `hermes`,
  including a stdout closed before the job starts.

**Native Windows (win32)**
- New OS layer `smp/osproc.py`; everything OS-specific goes through it, and Linux/WSL behaviour is unchanged.
  File locks: `fcntl.flock` → `msvcrt.locking`. Process facts (alive, start time, argv, executable):
  `/proc` → the Win32 API through ctypes (`NtQueryInformationProcess` for the command line). Port owner: `ss` →
  `netstat -ano`, matched by the foreign address `:0` because the state column is localised.
- **Engine lifecycle.** The engine starts in its own hidden console (`CREATE_NO_WINDOW`), outside the gateway's job
  object when the job allows it. Clean stop: a throw-away helper attaches to that console and sends `Ctrl+C`
  (llama-server's SIGINT path); after 25 s, `taskkill /T /F`. The runner clears an inherited "ignore Ctrl+C" so
  its engines honour it. An external engine server is ended with `TerminateProcess`: a console `Ctrl+C` would hit
  the user's whole terminal.
- **Detached runner / watcher** (the double fork on POSIX): a process with its own hidden console, outside the
  caller's job. Child environments keep what Windows programs need (`SYSTEMROOT`, `TEMP`, `APPDATA`, …; Winsock
  fails without `SYSTEMROOT`) and the runner gets `PYTHONUTF8=1`. Every state, log and registry file is read and
  written as UTF-8. `os.replace` retries briefly on sharing violations (a UI reading `state.json`).
- **`gpu_job.py`**: a Python port of `gpu_job.sh` with the same arguments, lock, marker, `MODE:`/`RESULT` lines
  and `JOB_TIMEOUT`. The guard, `sms_status` (`gpu_job`), the hints and the block messages know both wrappers and
  print the command for this OS (`tools.gpu_job_command()`).
- **Guard on Windows:** `C:\…\llama-server.exe` by hand, `taskkill` / `Stop-Process` on the engine, commands wrapped
  in `cmd /c` / `powershell -Command`, and `python.exe …\gpu_job.py`.
- **Engines:** `bin` resolves `llama-server` → `llama-server.exe` and a folder to the `.exe` inside it; process
  recognition ignores `.exe` and case. llama.cpp's default path is the MSVC layout (`build\bin\Release`);
  LM Studio looks in `~\.lmstudio\bin\lms.exe`; Basalt's checkout venv is `.venv\Scripts\python.exe`. Console
  tools (`nvidia-smi`, `--help`, `lms`) run without flashing a window.
- `plugin.yaml` / catalog entry: `platforms: [linux, windows]`.
- Tests: `tests/test_win32.py` runs against the real OS on both platforms: locks across processes, a fake engine
  stopped by `Ctrl+C` / SIGINT and by a tree kill, the port owner, the guard's Windows parsing and `gpu_job.py`
  end to end. POSIX-only tests are skipped on win32; the concurrent-writers test uses `spawn` there. The whole
  suite passes on Linux and on native Windows (Python 3.14).

**Basalt engine (beta)**
- New engine `basalt` (`smp/engines/basalt.py`): one `basalt serve <model.basalt>` process per model, like
  llama.cpp. Served under the registry name (`--alias`); readiness from `/health`, drain and activity from the
  Prometheus `/metrics`. `-c`, `--temp` and `--repeat-penalty` are translated to Basalt's flags; a pinned model
  gets `--gpu N`. `--max-context` counts as a context flag everywhere.
- **Swaps between engines.** A swap/restore/fallback to a model of another engine stops the current model,
  makes that engine active (`tools.activate_engine`, refused while the old engine still serves) and starts
  it. The preflight's "model engine is the active engine" refusal is replaced by "same host:port", because
  Hermes keeps calling one URL. Basalt's validation refuses a bare `--vision` (the server does too) and the
  preview suggests `--vision dynamic`.
- **Basalt's server Python.** Launched from the gateway, `basalt serve` found Hermes' own `python3` first on
  `PATH` and died on `import jinja2`. SMP now passes `--python`: `engines.basalt.python`, else the checkout's
  `.venv`, else the first `python3` with the server's requirements; validation fails before the swap when
  there is none. Validation also refuses `--peer-exclusive` without `--gpu-mode peer` on two cards (the engine
  exits on it).
- **Model editor for Basalt** (both UIs): the form follows the engine (`describe()["form"]`): `.basalt` file
  field, no mmproj (the backend no longer adds `--mmproj` for it), Basalt placeholders, `--max-context` as the
  shared context, and a static-check line in the preview. A Basalt flag catalog (`smp/basalt_help.py`) by
  topic, checked against the build's help and `--list-flags`, plus its other flags; preview lint for unknown
  flags and Basalt-specific fixes. `/models/parse_cmd` takes the editor's engine and imports
  `basalt serve <file> ...` lines and whole `basalt_config.json` (v2) files: one model with the `engine`
  section merged under it, its alias as the name; pasting one switches the editor to Basalt
  (`Engine.parse_import`). `--temperature` / `--repetition-penalty` are read and written by the Parameters
  card. `--lazy` is refused by validation; `--alias` / `--config` are dropped on save.

**Webapp (the new Hermes browser UI)**
- **The cause.** The Webapp only loads *desktop* plugins. Until now `desktop/plugin.js` registered only a
  312 px side pane and a status chip whose click did nothing.
  - A package's desktop half starts disabled, and closing a plugin's only pane turns the plugin off.
  - In either case, Settings → Plugins showed only the generic `config_schema` form, with no model list and
    no editors.
- **Full page** at `/smart-model-swap`, with a **Model Swap** entry in the sidebar: the counterpart of the
  old dashboard tab. It has the same controls as the pane: model slots, switch, GPU-job mode, automation,
  engines, model registry and editor, parameters and presets, SmartModelProvider, and the log.
- **Settings → Plugins → Smart-Model-Swap** opens the plugin's own page (`ctx.registerSettingsPage`).
  The generic schema form moves to its *Agent settings* sub-page.
- **⌘K** *Smart-Model-Swap: open the panel*. The status-bar chip now opens the page.
- **Load and error states:** the UI no longer draws empty model pickers when `/state` fails. It shows the
  error, a hint (`plugins.enabled`, restart the gateway) and a *Retry* button.
- **`plugin.yaml`:** `gpu_job_mode` and `after_gpu_job` declare `choices`, so the generic form shows lists
  instead of free text.

**Webapp UI redesign (after a UI/UX audit)**
- **Settings own the configuration.** Settings → Plugins → Smart-Model-Swap is now a set of native settings
  pages built from the SDK rows (`ListRow`, `ToggleRow`, `Select`, `SegmentedControl`):
  - *General* (landing page): model slots, active engine and the automation switches.
  - Sub-pages: *GPU jobs*, *Engines*, *Models*, *Parameters* and *Provider*.
  - It used to be a copy of the whole operations panel.
- **The Model Swap page is the operations panel.** It shows status and VRAM next to the primary ⇄ secondary
  switch, links to every settings page, and the runner log. Two columns on wide windows, one on narrow ones.
- **The side pane is compact:** status, VRAM, the switch and *Open Model Swap*.
- **Native controls.** Every field is an SDK `Input`, `Textarea` or `Select`, so fields now show keyboard focus.
  The old hand-made fields used a class missing from the app's precompiled CSS, so they showed none.
  Slot pickers have accessible names. The hand-made toggle, segmented control and GPU-mode list are gone.
- **Dialogs instead of browser prompts.** Deleting a model or preset, removing the provider, overwriting a
  preset, discarding unsaved edits, replacing on import and adding a duplicate parameter now ask in a
  `ConfirmDialog`. *Duplicate* asks for the copy's name in a dialog: `window.prompt` does not exist in Desktop,
  so Duplicate did nothing there.
- **Missing primary is flagged.** A `primary_model` that is not in the registry shows a warning with a
  shortcut to pick another one. Before, the gateway simply loaded nothing at start-up.
- **The model editor has the Description field again**, as the classic dashboard does.
- **Layout and colour fixes:**
  - The page width cap and the chip truncation use inline styles; their arbitrary classes did nothing.
  - Warnings use `var(--ui-warning, var(--ui-text-secondary))` like the core app, instead of a fixed amber
    with poor contrast on light themes.
  - The smallest text is now `text-xs`, except badges and metadata.
- **Data and language.** All surfaces share one query that polls every second during a swap and every 5 s
  otherwise; the manual timer is gone. The sidebar entry, the ⌘K command and the settings sub-page titles
  follow a change of the app language without a reload. Result messages are announced to screen readers
  (`aria-live`).
- **New `scripts/check_desktop_classes.py`:** lists the Tailwind classes in `desktop/plugin.js` that the
  app's CSS lacks.

**VRAM release gate after editing a model's flags**
- **The split counts now.** `vram_profile.json` records the `-ts` / `--device` split of each load. After a split
  edit, the measured need is moved to the new split (`source: measured-other-split`) instead of reusing the
  old per-GPU numbers.
  - A GPU that loses share sheds it at the smallest MiB-per-share seen; one that gains takes it at the largest.
  - What the main GPU holds on top of the layers stays where it is.
- **Smaller context = upper bound.** A measurement taken with a larger context than the current one is no
  longer scaled up to the declared minimum, so a context reduction cannot keep blocking a model that now fits.
- **Clearer refusals in the runner log:** auto-recover, resume and idle restore spell out which preflight
  checks failed instead of a bare "preflight failed".

## 0.6.0

**LM Studio engine (beta)**
- **LM Studio is a managed engine.** It also works from WSL with `lms.exe`.
  - SMP loads and unloads its models with the `lms` CLI (`lms load <key> --identifier <name> …`, `lms unload`)
    and never spawns or signals a process.
  - It starts the server with `lms server start` if needed.
  - Grace, drain, release gate, VRAM profile, fallback and the watcher are the same as for llama.cpp.
- **Exact keys only.** A model has a `model_key` (the exact key from `lms ls`) instead of a `gguf`, and its
  `args` are `lms load` options.
  - `lms load` matches keys loosely and loads another model for an unknown key, so SMP only loads an exact,
    known key.
  - The validation (`--estimate-only`, nothing loads) rejects a key that resolves to another model.
- **Editor:** the GGUF field becomes a model-key field, with a picker of the keys LM Studio knows
  (`GET /engines/models`).
- **Identity check:** it only counts loaded models (LM Studio's `/v1/models` lists every downloaded model).
- **Unloaded behind SMP's back:** a model unloaded from the LM Studio UI or by a TTL is treated as a crash
  (auto-recover).
- **Guard:** with LM Studio active, `lms load` and `lms unload` run by hand are blocked.
- **Engine contract:** engines declare a `lifecycle`: `process` (one process per model, stopped by signal)
  or `daemon` (a resident server with `load` / `unload` / `loaded`).

**Activity without engine counters**
- `pre_llm_call` marks every agent LLM call (`cache/…/last_turn`).
- The idle restore counts these calls as activity on any engine.
- On an engine without a request counter (LM Studio), the drain waits until the last call is
  `max(drain_quiet_s, 30 s)` old.

**Consolidation** (one module, no split: tests and the sandbox rely on patching `tools.*`)
- One fallback loop in the runner (`_load_first`) for a failed load, a release-gate timeout and autostart.
  - A release-gate fallback now skips models that failed recently.
- Shared `models_by_size()` / `smallest_model()` (they were computed in four places).
- Shared `release_margin()`; `vram_budget` reuses `llm_server_pids()`; the hints use `busy_state()`.

## 0.5.1

**Incident of 2026-11-13: the primary did not come back**
- **Fix: a killed command took the model load with it.** `hermes sms restore --wait` run in a foreground terminal hit the tool's 180 s timeout, and Hermes killed its whole process tree. That tree included the runner and the `llama-server` it was loading: `systemd-run --scope` keeps the process a child of whoever spawned it.
  - The runner and the watcher are now transient user **services** (`sms-runner-*.service`, parent: systemd), or double-forked without a user systemd. They are never descendants of the gateway, the CLI or `gpu_job.sh`.
  - Models keep their own `sms-llm-*` scope.
  - The runner registers its own PID and process start time.
  - A freshly spawned runner counts as busy for 30 s until it does.
- **Interrupted swaps resume.** A swap/restore/start whose runner died mid-flight is relaunched once by the watcher, without counting it as a model failure.
  - Before, a SIGKILLed load was logged as "died on its own", the primary was excluded for 30 min, and the small model was loaded instead.
  - A watcher that finds a failed swap with nothing serving loads a model again instead of exiting with "stopped on purpose".
- **Fix: an idle ComfyUI blocked the idle restore forever.** Only work in ComfyUI's queue (`/queue`) now pauses the idle clock.
  - When the primary does not fit because an idle ComfyUI caches models, ComfyUI is asked to unload them (`POST /free`; new setting `comfy_free_on_idle`, default on, in both UIs). It is never killed.
  - Start-up uses the same rule.
  - The watcher logs when ComfyUI pauses it; before, it did so silently.

**Guard**
- **Blocks blocking `hermes sms` commands in the foreground:** `swap|restore --wait`, `wait`, `after-job`, `stop --graceful`. They are allowed with `background=true` and `notify=true`. The message points to `sms_restore` as the last tool.
- **No more blanket exemptions.** Mentioning `hermes sms` or `gpu_job.sh` used to exempt a whole command: `echo hermes sms; pkill llama-server` passed. Every segment is checked now, and only an executed `gpu_job.sh` lets ComfyUI through.
- **ComfyUI launched by hand is blocked while any model is loaded** or a swap runs, not only the primary.
- `guard_tools`, `block_when_unloaded` and `comfy_free_on_idle` are parsed as booleans (`"false"` was truthy).

**Waits and GPU jobs**
- **Swap budget.** Every `--wait`/`--timeout` defaults to the worst case of that swap, computed from the settings (`sms_status` → `swap_budget_s`; ≈ 22 min for a 420 s load). Before, the fixed 900 s could give up on a swap that was still draining a long reply.
- **`--wait` waits for a running swap** and asks again, instead of failing at once. `wait` ignores a result older than its launch, so a killed runner is no longer reported with the previous swap's outcome.
- **`after-job` no longer measures VRAM mid-swap.** It waits for a running swap first, and treats "another swap holds the lock" as wait-and-retry; `hermes sms check` does the same. This fixes a job whose FREE step timed out, then failed to bring any model back while the swap finished behind it.
- **`gpu_job.sh`:**
  - one job at a time (`flock`; a second one exits 3);
  - ComfyUI URL and `nvidia-smi` come from the settings (`job-layout --plain` gained fields);
  - optional `JOB_TIMEOUT`;
  - the marker records the applied mode (correct veto message);
  - job logs are kept for 14 days.

**State, agent guidance, cleanup**
- **`state.json` and `vram_profile.json` are updated under a file lock.** Concurrent writers (gateway, CLI, runner, watcher) used to drop each other's fields. A state file that does not parse is kept as `state.json.corrupt`.
- **One watcher at a time,** enforced by a lock held for its whole life instead of a PID file.
- **Agent guidance:**
  - the skill (1.1.0), the deep-work hint and the tool schemas no longer recommend a foreground `restore --wait`; `sms_restore` as the last tool is the way;
  - "never start ComfyUI outside `gpu_job.sh`";
  - what to do after a timeout or `free=FAILED`;
  - `force` added to `sms_swap`/`sms_restore`;
  - the long small-model hint is shown once per cooldown;
  - the unloaded veto also covers an interrupted swap and no longer depends on `inject_status`.
- **Runner and watcher environment.** They get an allow-listed environment, without provider API keys.
- **UIs.** Both show the watcher, other GPU users and recent failures. `sms_status` returns `watcher`, `failures` and `swap_budget_s`.
- **Removed:** a duplicate `_pid_alive` (the one in use treated an unreadable process as alive), `stop_llm`, `vram_available_for_swap`. The `/proc` scan for the engine reads `models.json` once instead of once per process. `/swap` usage messages are localized.
- **Docs:** README sections Timeouts, Troubleshooting and Development; INSTALL uninstall order; dashboard manifest version.

**Earlier unreleased changes, shipped in 0.5.1**

- **Fix: a GPU job result that was never delivered.** The guard now also refuses `gpu_job.sh` in the background without `notify=true`. With a list of patterns (`notify=["^SAVED="]`) Hermes sends no notification when the job ends, so the agent stayed silent until asked. The guard message, the skill and the template name the real parameter (`notify=true`, not `notify_on_complete`), and the hint for the small model says to send the file of the `SAVED=` line.
- **Fix: the guard blocked commands that only read `gpu_job.sh`** (`head`, `cat`). It now acts when the script is executed.
- **Fix: a swap cut a request that had just started.** The drain waits until the engine has been idle for `drain_quiet_s` (new setting, default 8 s) instead of trusting one idle read, and looks once more right before the stop.
- **Fix: the watcher quit when the engine was slow to answer.** A server whose process is alive but does not answer `/health` (a host under memory pressure) is still watched; before, the watcher logged "stopped on purpose" and exited.
- **Auto-recover reloads a model that was stopped from outside.** A model whose log ends with a clean shutdown (a signal that did not come from SmartModelProvider) is loaded again once, instead of being replaced by a smaller one for 30 minutes.
- A value-less switch repeated in the engine's `common_args` and in the model's args (`--metrics`) is passed once.
- `runner.log` and the engine logs keep one previous generation after 5 MB; expired failure records are dropped.
- Manifest: removed the `entry` field, which Hermes does not know and reported on every plugin load.
- Tests (`tests/`, standard library `unittest`).

## 0.5.0

**Catalog review**
- **Minimal environment for the engine and `nvidia-smi`.** They no longer inherit the Hermes process environment (provider API keys included): only `PATH`, `HOME`, `LANG`/`LC_*`, `LD_LIBRARY_PATH`, `TMPDIR`, `USER`/`LOGNAME`, `CUDA_*`, `GGML_*`, the user-bus variables `systemd-run --user --scope` needs (`XDG_RUNTIME_DIR`, `DBUS_SESSION_BUS_ADDRESS`), plus the `env` overrides of the engine and the model in `models.json`. A model that needs another variable (e.g. `HF_TOKEN`) declares it there.
- **Active profile.** State, logs and the provider install resolve the home through `hermes_constants.get_hermes_home()`; the detached runner and `gpu_job.sh` follow the same home (`HERMES_HOME`).
- Gateway detection uses `gateway.status.looks_like_gateway_command_line`; the dashboard no longer injects its stylesheet (the host loads the manifest css); settings are written with `ctx.set_config` when the plugin context exists in the process.

**Features and fixes**
- **Start-up always loads the primary.** When the gateway starts and a non-primary model was left serving (e.g. across a gateway restart), it is swapped for the primary through a normal restore (grace, drain, release gate; falls back to what was serving). Before, autostart only acted when nothing held the port. A running `gpu_job.sh` or ComfyUI is left alone (the idle restore brings the primary back). `hermes sms start` is unchanged: it only loads when nothing is serving.
- **Fast reply after a GPU job.** `gpu_job.sh` no longer reloads the primary when the job ends: the small model (already loaded, or the smallest that fits after `none`) delivers the result. The primary returns on demand (`sms_restore`) or through the idle restore. New setting `after_gpu_job` (`small` default, `primary` = old behaviour) and CLI `hermes sms after-job`.
- **`gpu_job.sh auto`.** Machine-aware placement: with 2+ GPUs the small model is loaded whole on one GPU (`hermes sms swap <model> --gpu N`, `sms_swap(gpu=N)`) and the job gets another GPU (`$SMS_TASK_GPU`), so no reload is needed when it ends; with one GPU the LLM is unloaded during the job. New CLI `hermes sms job-layout`; `sms_plan` returns it as `gpu_job_auto`. Pinned layouts get their own VRAM profile.
- **GPU job mode selector** in the dashboard and Desktop (setting `gpu_job_mode`): **Auto** (best for the machine), **None** (unload the LLM), **Nano** (keep the small model), **Multi** (small model on one GPU, another GPU for the job) and **Keep** (leave the loaded model alone). `gpu_job.sh auto` applies the selected mode; a mode that is not possible degrades to None and says why. API: `GET /state` → `gpu_job_modes`, `POST /gpu_job/mode`; CLI: `hermes sms job-layout --mode`.
- **Automation settings in both UIs** (dashboard card and Desktop section, `POST /settings`): which model answers after a GPU job, idle minutes before the primary returns, auto-recover and primary autostart. The Desktop pane also gains per-GPU VRAM bars and a clearer GPU-mode picker.
- **Fix (Desktop): styles that never applied.** The Desktop app ships precompiled CSS, so Tailwind classes it does not use itself do nothing in a plugin; the warning colour, error borders and the switch geometry now use inline styles.
- **Auto-recover** (setting `auto_recover`, default on). A model that fails to load, or whose server dies while serving, is replaced by another model that fits (the primary first, then from small to big) instead of leaving the agent without an LLM. The watcher now runs for every model, the primary included. A model that just failed is not retried automatically for 30 minutes.
- **Fix: crash on a single-GPU launch.** `-sm tensor|row` is dropped when the model can only use one GPU (pin, `--device X`, single `CUDA_VISIBLE_DEVICES`): llama-server loaded and then aborted on the first decode (`GGML_BACKEND_SPLIT_AXIS_UNKNOWN`).
- **Fix: release gate inflated the need** of a model whose context was reduced (stale auto-raised `min_free_vram_gb`), blocking the primary although it fitted.
- **Fix: idle restore never fired** while a resident process (e.g. an embeddings daemon) held any VRAM.
- **Fix: drain cut live generations** after `drain_timeout_s`: llama.cpp's token totals only move when a request ends; progress now also follows `n_decode_total`.
- No grace countdown when nothing is serving.

## 0.4.0

**Automatic routing**
- **Bundled skill `smart-model-swap:smart-model-routing`.** Decision rules for big vs small (GPU jobs, deep work, quick or voice chat), plus `templates/gpu_job.sh`, which frees VRAM, runs a job and always restores the primary.
- **Idle restore.** A watcher brings the primary back after `idle_restore_min` minutes without engine activity, once its VRAM is free.
- **Hints** (`pre_llm_call`). One line is added to the turn when a GPU job is requested on the primary, deep work on the small model, or a voice conversation is detected (`pre_transcription`).
- **Guard** (`pre_tool_call`). Vetoes commands that stop, kill or launch `llama-server` behind SmartModelProvider, ComfyUI launches while the primary holds the GPU, and `gpu_job.sh` run in the foreground.
- **Unloaded on purpose.** While a GPU job or a model load is in flight, a new turn ends at once with an explanation instead of failing with `HTTP 503 Loading model`.

**Swaps**
- **Progress-aware drain.** In-flight replies may finish while they keep generating (`drain_max_s`); a request is cut only when it stalls (`drain_timeout_s`).
- **Release gate.** Before loading a model, every GPU it uses must have room for it. The per-GPU need is measured on each load and stored as a median per context size. If the VRAM is not freed, the previous model is reloaded instead.
- **`sms_plan`** works per GPU from the measured usage, assumes single-GPU tasks such as ComfyUI by default, and returns an `action` (`stay` / `swap` / `unload` / `impossible`).
- **Blocking CLI.** `hermes sms swap|restore --wait`, `hermes sms wait`, `hermes sms check`, `hermes sms stop --graceful`.
- A swap or restore to the model that is already loaded is a no-op; `--force` reloads it.

**Models and UI**
- **Shared context.** Saving a model's `-c` applies it to every model of the engine, because Hermes caches one context length per model id.
- **Model names** accept upper and lower case and the basic signs `. _ - + ( ) [ ] ,`. Lookups are case-insensitive.
- **English and Spanish.** Both UIs follow the Hermes language picker. Backend messages follow the UI language, or `display.language` elsewhere.
- **GPU job status.** The UIs show "LLM unloaded for a GPU job" instead of "server down" while a `gpu_job.sh` runs.
- `models.example.json` seeds the registry on a fresh install; the live `models.json` is not tracked.

**Fixes**
- Plugin settings are written through the public `hermes_cli.config.save_config` (catalog rule 9).
- A zombie idle watcher no longer prevents a new one from starting.

## 0.3.0
- **SmartModelProvider** launches and stops the inference engine itself; the plugin no longer depends on a systemd unit.
- The primary model autostarts with the gateway.
- **Launch-parameter editor** with a `--help`-driven catalog, command-line import, preview and validation.
- Ollama, vLLM and LM Studio engines (detection only).
