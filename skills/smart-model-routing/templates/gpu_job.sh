#!/usr/bin/env bash
# gpu_job.sh — run a GPU-heavy job with the small model loaded (or none), then ALWAYS leave a model serving.
#
#   gpu_job.sh <auto|none|nano|multi|keep|model-name> -- <job command...>
#
#   auto    (recommended) the mode the user picked in the UI (setting gpu_job_mode). Its default,
#           also called "auto", chooses for THIS machine: multi with 2+ GPUs, otherwise none.
#   none    unload the LLM during the job: all the VRAM goes to the job.
#   nano    keep the small model loaded (its normal layout) so the agent has a brain meanwhile.
#   multi   small model whole on ONE GPU; another GPU is left to the job. One GPU only -> none.
#   keep    do not touch the loaded model (light jobs that fit beside it).
#   <name>  swap to that registry model for the job (legacy form).
#
#   The job reads the GPU it must use from $SMS_TASK_GPU (ComfyUI --cuda-device).
#   Force the job's GPU with TASK_GPU=<n> in the environment.
#   JOB_TIMEOUT=<seconds|30m|2h> stops a job that hangs (timeout(1), TERM then KILL).
#   One gpu_job.sh at a time: a second one exits with code 3 without touching the LLM.
#   The job command is checked BEFORE the LLM is touched: one that cannot start (program not
#   found, a shell builtin such as `cd`, a .py file run by bash, a missing script) exits with
#   code 2 and "RESULT job=INVALID". A compound job goes inside: bash -c 'cd /dir && ./run'.
#
# gpu_job.sh must be the WHOLE command: nothing after it (`&&`, `;`, `|` or `&` end the job and
# what follows runs outside it). The terminal tool already runs it in the background.
# Run it from the terminal tool with background=true and notify=true (exactly true, not a list of patterns). The completion
# notification wakes the agent on the model named in "RESULT model=" (the small one by default,
# setting after_gpu_job; the big one comes back on demand or when idle). Read the log/RESULT
# lines, not the exit code alone.
#
# Uses ONLY the SmartModelProvider CLI (`hermes sms ...`). Never `systemctl llama-server`,
# `pkill llama-server`, or a hand-launched llama-server: SMP owns the engine port.
set -uo pipefail

SMALL="${1:?usage: gpu_job.sh <auto|none|nano|multi|keep|model> -- <command...>}"; shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "usage: gpu_job.sh <auto|none|nano|multi|keep|model> -- <command...>" >&2; exit 2; }

HERMES="${HERMES_BIN:-hermes}"
# SMP's state is machine-wide: the Hermes root home, also from a profile (<root>/profiles/<name>),
# as tools.state_home() resolves it. The marker and the lock must be the ones the plugin reads.
SMS_HOME="${HERMES_HOME:-$HOME/.hermes}"
case "$SMS_HOME" in
  */profiles/*)
    _root="${SMS_HOME%/profiles/*}"
    if [ "${_root##*/}" = ".hermes" ] || [ -f "$_root/config.yaml" ]; then SMS_HOME="$_root"; fi ;;
esac
SMS_CACHE="$SMS_HOME/cache/smart-model-swap"
LOG="${GPU_JOB_LOG:-$SMS_CACHE/gpu_job_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "$(dirname "$LOG")" "$SMS_CACHE"
# The log file is the record: write it first. Our stdout can vanish (the terminal that started
# us went away); a write there must neither lose the line nor kill this script (SIGPIPE), so it
# goes through a subshell, and the job's output through `tee -p` (keeps writing the file).
log(){
  local line; line="[$(date +%H:%M:%S)] $*"
  printf '%s\n' "$line" >>"$LOG"
  ( printf '%s\n' "$line" ) 2>/dev/null || true
}
TEE=(tee -a)
tee -p -a /dev/null </dev/null >/dev/null 2>&1 && TEE=(tee -p -a)

# One job at a time: a second job would swap the LLM under the first one.
exec 9>"$SMS_CACHE/gpu_job.lock"
if ! flock -n 9; then
  log "RESULT free=FAILED — another gpu_job.sh is running (see $SMS_CACHE/gpu_job.active); job NOT run"
  exit 3
fi
# Old job logs: keep two weeks.
find "$SMS_CACHE" -maxdepth 1 -name 'gpu_job_*.log' -mtime +14 -delete 2>/dev/null

# Marker: while it exists with our PID, SMP's idle watcher will not restore the primary mid-job.
# Second field: what happens to the LLM (none | keep | the model kept), for the UIs and the veto.
MARK="$SMS_CACHE/gpu_job.active"
echo "$$ ${SMALL}" > "$MARK"

COMFY_URL="http://127.0.0.1:8188"
SMI="$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)"

# Why the job cannot start (empty = it can). Checked before the LLM is touched: on 2026-12-17..20
# five swaps were spent on jobs that died in their first second.
job_problem(){
  local prog="$1" t base script="" a
  t=$(type -t -- "$prog" 2>/dev/null)
  case "$t" in
    file) ;;
    "")
      case "$prog" in
        *" "*) echo "'$prog' is ONE argument holding a whole command line. Pass the words separately, or a compound job as: bash -c 'cd /dir && ./run'" ;;
        *)     echo "'$prog' not found: not a program on PATH nor an executable file (from $(pwd))" ;;
      esac
      return ;;
    *)
      echo "'$prog' is a shell $t, not a program: the job would be only '$*' and anything after && ; | would run outside it. Wrap a compound job: bash -c 'cd /dir && ./run'"
      return ;;
  esac
  base=${prog##*/}
  shift
  case "$base" in
    bash|sh|zsh|dash)
      for a in "$@"; do
        case "$a" in -c|-lc|-ic|-lic|-s) return ;; -*) continue ;; *) script="$a"; break ;; esac
      done
      case "$script" in
        "") ;;
        *.py) echo "'$base $script' runs a Python file with $base: run it with its Python interpreter" ;;
        */*|*.*) [ -f "$script" ] || echo "script '$script' not found (from $(pwd))" ;;
      esac ;;
    python*|py|py.exe)
      for a in "$@"; do
        case "$a" in -c|-m) return ;; -*) continue ;; *) script="$a"; break ;; esac
      done
      case "$script" in
        *.py) [ -f "$script" ] || echo "script '$script' not found (from $(pwd))" ;;
      esac ;;
  esac
}

restored=0
restore(){
  [ "$restored" = 1 ] && return
  restored=1
  if curl -sf --max-time 3 "$COMFY_URL/system_stats" >/dev/null 2>&1; then
    log "WARNING: ComfyUI ($COMFY_URL) is still up — the job should stop it (an idle one is asked to free its VRAM later)"
  fi
  # Which model delivers the result is the plugin's call (setting after_gpu_job):
  #   small   (default) keep the small model that is loaded, or load the smallest that fits if
  #           the LLM was unloaded: the reply comes fast. The primary returns on demand
  #           (sms_restore) or by itself after idle_restore_min.
  #   primary reload the primary now (slower); falls back to the small one if its VRAM is held.
  log "AFTER-JOB: making sure a model is serving to deliver the result"
  local prefer=()
  [ "$SMALL" != none ] && [ "$SMALL" != keep ] && prefer=(--prefer "$SMALL")
  local out rc model
  # no --timeout: the CLI waits as long as a swap can legitimately take (settings)
  out=$("$HERMES" sms after-job ${prefer[@]+"${prefer[@]}"} 2>&1); rc=$?
  echo "$out" >>"$LOG"
  model=$(echo "$out" | sed -n 's/^ *"current": *"\([^"]*\)".*/\1/p' | tail -1)
  if [ $rc -eq 0 ]; then log "RESULT model=${model:-?} (restore=ok)"; else
    log "RESULT restore=FAILED (rc=$rc) — no model serving; see $SMS_CACHE/runner.log; the agent should call sms_restore"
  fi
}
trap 'restore; rm -f "$MARK"' EXIT
trap 'log "INTERRUPTED"; exit 130' INT TERM

log "job: $*"
problem=$(job_problem "$@")
if [ -n "$problem" ]; then
  restored=1   # the LLM was never touched: nothing to bring back
  log "RESULT job=INVALID — $problem; job NOT run (the LLM was not touched)"
  exit 2
fi
LLM_GPU=""
case "$SMALL" in
  auto|none|nano|multi|keep)
    # named mode: the plugin decides what it means on this machine (auto = the UI setting)
    asked="$SMALL"
    mode_arg=(); [ "$asked" != auto ] && mode_arg=(--mode "$asked")
    layout=$("$HERMES" sms job-layout --plain ${mode_arg[@]+"${mode_arg[@]}"} ${TASK_GPU:+--task-gpu "$TASK_GPU"} 2>>"$LOG" | tail -1)
    read -r l_do l_model l_llm l_task l_applied l_budget l_cache l_comfy l_smi <<<"$layout"
    [ -n "${l_comfy:-}" ] && COMFY_URL="$l_comfy"
    [ -n "${l_smi:-}" ] && [ "$l_smi" != "-" ] && SMI="$l_smi"
    case "$l_do" in
      small) SMALL="$l_model"; [ "${l_llm:--}" != "-" ] && LLM_GPU="$l_llm" ;;
      keep)  SMALL=keep ;;
      none)  SMALL=none ;;
      *)     SMALL=none; l_applied="none (no layout from 'hermes sms job-layout': $layout)" ;;
    esac
    log "MODE: asked=$asked applied=${l_applied:-?} model=${l_model:--} llm_gpu=${l_llm:--} task_gpu=${l_task:--}"
    [ "${l_task:--}" != "-" ] && export SMS_TASK_GPU="$l_task"
    ;;
esac
[ -n "${TASK_GPU:-}" ] && export SMS_TASK_GPU="$TASK_GPU"
echo "$$ ${SMALL}" > "$MARK"
case "$SMALL" in
  none) log "FREE: unloading the LLM"
        # graceful: 10 s grace + drain, so the agent's last reply is not cut mid-stream
        "$HERMES" sms stop --graceful >>"$LOG" 2>&1; rc=$? ;;
  keep) log "FREE: nothing to do (the loaded model stays)"; rc=0 ;;
  *)    log "FREE: swapping to '$SMALL'${LLM_GPU:+ on GPU $LLM_GPU}"
        # no --timeout: waits as long as this swap can legitimately take (settings)
        "$HERMES" sms swap "$SMALL" ${LLM_GPU:+--gpu "$LLM_GPU"} --wait >>"$LOG" 2>&1; rc=$? ;;
esac
if [ $rc -ne 0 ]; then
  log "RESULT free=FAILED (rc=$rc) — job NOT run"
  exit 1
fi
log "FREE ok"
"$SMI" --query-gpu=index,memory.used,memory.free --format=csv,noheader 2>/dev/null | "${TEE[@]}" "$LOG"

log "JOB start${JOB_TIMEOUT:+ (timeout $JOB_TIMEOUT)}"
if [ -n "${JOB_TIMEOUT:-}" ]; then
  timeout --signal=TERM --kill-after=30 "$JOB_TIMEOUT" "$@" 2>&1 | "${TEE[@]}" "$LOG"
else
  "$@" 2>&1 | "${TEE[@]}" "$LOG"
fi
job_rc=${PIPESTATUS[0]}
[ "$job_rc" = 124 ] && [ -n "${JOB_TIMEOUT:-}" ] && log "JOB TIMEOUT after $JOB_TIMEOUT"
log "RESULT job_rc=$job_rc"
exit "$job_rc"   # the EXIT trap brings a model back before the notification fires
