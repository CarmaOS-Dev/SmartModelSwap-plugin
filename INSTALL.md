# Smart-Model-Swap: installation guide (v0.6.0)

## Requirements
- Hermes Agent **0.23.0** or newer.
- Linux, WSL2 or native Windows, with an NVIDIA GPU and `nvidia-smi`. On WSL2 the plugin also looks for `/usr/lib/wsl/lib/nvidia-smi`; on Windows it finds `nvidia-smi.exe` on `PATH` (the driver installs it in `System32`).
- A built `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and at least one GGUF model. Two are needed to swap: a big **primary** model and a small one.
- Optional (Linux): a systemd user session (`systemd-run --user`). With it, the engine runs in its own transient scope and survives gateway restarts; without it, the engine runs in its own process session. On Windows the engine always runs in its own hidden console, outside the gateway's job object when the job allows it (see [Windows](#windows)).
- No Python dependencies: the plugin uses the standard library only.

## 1. Install
From the plugin catalog:

```bash
hermes plugins install smart-model-swap
hermes plugins enable smart-model-swap
```

Or from source:

```bash
git clone https://github.com/CarmaOS-Dev/SmartModelSwap-plugin ~/.hermes/plugins/smart-model-swap
hermes plugins enable smart-model-swap
```

## 2. Configure the engine and your models
On first load the plugin copies `models.example.json` to `models.json`. That file is the live registry, and git does not track it. Edit it from the dashboard tab (**Engines · SmartModelProvider → configure**, **Models → edit**), from the **Model Swap** page in the Webapp or Desktop, or by hand.

A reinstall that replaces the plugin folder (for example from the catalog) also replaces `models.json` with the example. Back it up first.

**Webapp / Desktop:** the package's desktop half starts disabled. Turn it on in **Capabilities → Plugins**. The **Model Swap** entry then appears in the sidebar, and **Settings → Plugins → Smart-Model-Swap** shows the plugin's own page. Until you turn it on, Settings shows only the generic form. The README's *Where the UI lives* section has the details.

**`engines.llamacpp`**
- `bin`: path to `llama-server` (`~` is expanded).
- `host` / `port`: where the engine listens, `127.0.0.1:8080` by default.
- `common_args`: flags shared by every model.
- `env`: extra environment, e.g. `CUDA_VISIBLE_DEVICES=0,1`.

**`models[]`**
- `name`: letters, digits and `. _ - + ( ) [ ] ,`.
- `gguf`, `mmproj` and `args` (the model's own flags).
- `min_free_vram_gb` and `load_timeout_s`.

**Rules**
- Keep the **same `-c` on every model**: Hermes caches one context length per model id. The editor enforces it.
- Set the plugin setting `primary_model` to the big model (or pick it in the **primary** slot of the UI).

**Plugin settings** live under **Settings → Plugins → smart-model-swap** in Hermes Desktop, or under `plugins.entries.smart-model-swap.settings` in `config.yaml`. The full list is in the README. The ones you are most likely to change are also in the plugin's own UIs (dashboard card and the Webapp / Desktop page):

| Setting | Default | What it does |
|---|---|---|
| `autostart_primary` | on | The gateway always starts on the primary model (see step 3). |
| `idle_restore_min` | 15 | Minutes of inactivity on a smaller model before the primary comes back. 0 disables. |
| `auto_recover` | on | If a model fails to load or its server dies, load another one that fits. |
| `gpu_job_mode` | `auto` | What `gpu_job.sh auto` does with the LLM during a GPU job (step 4). |
| `after_gpu_job` | `small` | Which model answers when a GPU job ends: `small`, or `primary` to reload the big one at once. |
| `comfy_free_on_idle` | on | When the primary is due back but an idle ComfyUI keeps models in VRAM, ask it to unload them (`/free`). |

**Coming from a `llama-server` systemd unit?** Disable it so it does not race SMP for the port at boot: `systemctl --user disable --now llama-server`. SMP never reads or starts it.

## 3. Start and check
Restart the gateway so the plugin registers its tools and hooks and loads the primary model.

**Start-up rule.** With `autostart_primary` on (the default), the gateway always ends its start-up on the primary:
- nothing is serving: the primary is loaded in the background, after waiting up to `gpu_wait_s` (180 s) for the NVIDIA driver and the model file;
- a smaller model was left serving (for example across a gateway restart): it is swapped for the primary through a normal restore (grace countdown, drain, release gate; if the primary does not fit, the model that was serving stays);
- a `gpu_job.sh` or ComfyUI is running: nothing is touched, and the primary comes back through the idle restore.

`hermes sms start` does only the first case: it never replaces a model that is serving.

Then check:

```bash
hermes sms wait          # block until the start-up load finishes
hermes sms status        # engine, current model, per-GPU VRAM, swap state
hermes sms plan --needed-free-gb 8
hermes sms swap <small-model> --wait
hermes sms check         # may the primary load now? lists who holds the GPU
hermes sms restore --wait
```

These `--wait` forms are for **your** terminal. The agent never runs them in the foreground (the guard blocks it): it calls `sms_swap`/`sms_restore` as the last tool of its turn.

Each load records the VRAM the model takes per GPU (`~/.hermes/cache/smart-model-swap/vram_profile.json`). `sms_plan` and the release gate use these numbers after the first load of each model. A Basalt model fills the free VRAM with its expert cache, so the gate asks Basalt what a start needs (`basalt --gpu-plan`) instead.

## 4. GPU jobs (ComfyUI, training, …)
Run GPU-heavy work through the bundled script, in the background. It frees VRAM, runs the job and always leaves a model serving:

```bash
bash ~/.hermes/plugins/smart-model-swap/skills/smart-model-routing/templates/gpu_job.sh auto -- bash /path/to/my_job.sh
```

- `auto` applies the mode chosen in the UI (`gpu_job_mode`): **Auto** (best for the machine: small model on one GPU and the job on another with 2+ GPUs, no LLM with one GPU), **None** (unload the LLM), **Nano** (keep the small model), **Multi** (small model on one GPU, another GPU for the job) or **Keep** (leave the loaded model alone). A mode that is not possible degrades to None.
- The job reads its GPU from `$SMS_TASK_GPU` (ComfyUI: `--cuda-device "${SMS_TASK_GPU:-0}"`).
- `hermes sms job-layout` prints what `auto` will do on this machine.
- When the job ends, the small model answers (`after_gpu_job`); the primary returns on demand or when idle.
- Each run writes `gpu_job_<date>.log` in the cache folder; read its `RESULT` lines.
- On Windows run the Python port instead; it takes the same arguments and writes the same log:
  `python %USERPROFILE%\.hermes\plugins\smart-model-swap\skills\smart-model-routing\templates\gpu_job.py auto -- python C:\path\to\my_job.py`

## 5. Optional
- **SmartModelProvider as a Hermes model provider:** use **Install** in the dashboard tab or Desktop pane, or `hermes sms provider install`. Then pick it with `/model`.
- **Bundled agent skill:** `skill_view("smart-model-swap:smart-model-routing")`. It holds the routing rules and `skills/smart-model-routing/templates/gpu_job.sh`, which runs GPU jobs with the LLM swapped out and always leaves a model serving (the small one by default).

## State and logs
Everything lives in `~/.hermes/cache/smart-model-swap/`, shared by every Hermes profile (one engine per machine):
- `runner.log`: swaps, restores, start-up, idle watcher and auto-recover;
- `llama-<model>.log`: engine output;
- `gpu_job_<date>.log`: one per `gpu_job.sh` / `gpu_job.py` run; `gpu_job.active` marks a job in progress;
- `state.json` (+ `state.lock`): swap state machine; `idle_watch.json` (+ `idle_watch.lock`): the running watcher;
- `gpu_job_*.log` (kept 14 days), `gpu_job.active`, `gpu_job.lock`: GPU jobs;
- `vram_profile.json`: measured VRAM;
- `guard.log`: blocked commands;
- `ui.json`: UI slots.

With a non-default Hermes profile (`HERMES_HOME`), the folder is under that home.

## Windows
Native Windows (`sys.platform == "win32"`) works like Linux, with these differences:

| | Linux / WSL2 | Windows |
|---|---|---|
| Engine process | own session (or a systemd scope) | own hidden console; out of the gateway's job object when allowed |
| Clean stop | `SIGINT` to the engine's process group | `Ctrl+C` on the engine's own console (llama-server shuts down cleanly on both) |
| Forced stop (after 25 s) | `SIGKILL` to the group | `taskkill /T /F` (the process tree) |
| Who holds the port | `ss` | `netstat -ano` |
| GPU-job wrapper | `gpu_job.sh` (bash) | `gpu_job.py` (same arguments and log lines) |
| Default llama.cpp path | `~/llama.cpp/build/bin/llama-server` | `~\llama.cpp\build\bin\Release\llama-server.exe` |

- `bin` may name the `.exe` with or without the extension, or the folder that holds it.
- An engine server that SMP did not start (`server.mode: external`) is ended with `TerminateProcess`: Windows has no way to send `Ctrl+C` to one process without the rest of its console.
- The guard also recognises `taskkill` / `Stop-Process` on the engine, `llama-server.exe` launched by hand, and commands wrapped in `cmd /c` or `powershell -Command`.
- Logs and state files are UTF-8; the runner and watcher run with `PYTHONUTF8=1`.

## Uninstall
```bash
hermes sms stop
hermes sms provider remove   # only if you installed the provider (before disabling: the CLI comes with the plugin)
hermes plugins disable smart-model-swap
```
Then delete `~/.hermes/plugins/smart-model-swap` and, optionally, `~/.hermes/cache/smart-model-swap`.

## Troubleshooting
| Symptom | What to check |
|---|---|
| `nvidia-smi: No such file` | The default setting is the WSL path. On native Linux and Windows the plugin falls back to `nvidia-smi` on `PATH`; set `nvidia_smi` to its full path if it is elsewhere. |
| Windows: every swap waits ~25 s at the stop | The engine ignored `Ctrl+C` and was force-stopped. Check `runner.log` for `Ctrl+C ignored`; a launcher that wraps the engine (a `.bat`) may swallow it: point `bin` at the `.exe`. |
| Model never comes up | Read `runner.log` and `llama-<model>.log`. Run `hermes sms cmd <model>` to see the exact launch line. |
| `RESOURCES NOT RELEASED` in `runner.log` | Another process holds the VRAM. `hermes sms check` lists who. |
| The small model was loaded and the big one came back after a gateway restart | Expected: start-up always loads the primary. Turn `autostart_primary` off to keep whatever is serving. |
| The gateway started but a smaller model is still serving | A GPU job or ComfyUI was running, or the primary did not fit: see `smart-model-swap autostart` in the gateway log and `runner.log`. `hermes sms check` lists who holds the VRAM; then `hermes sms restore`. |
| A different model than the one requested is serving | Auto-recover replaced a model that failed. `hermes sms status` → `last_result` and `runner.log` (`auto-recover`) say why. |
| `server.mode: external` in `sms_status` | Something started `llama-server` outside SMP. Stop it and run `hermes sms restore`. |
| More symptoms (interrupted swaps, small model stuck, `free=FAILED`) | See **Troubleshooting** in the README. |
| Slow loads on WSL2 | GGUFs on a Windows drive (`/mnt/<drive>`, 9p) read at ~150 MB/s. Copies on the Linux filesystem load about 10× faster. |
