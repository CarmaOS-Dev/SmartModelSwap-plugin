"""Operating-system layer: file locks, process facts, spawning and stopping.

Everything SMP needs from the OS goes through here so the rest of the plugin
stays the same on Linux/WSL and on native Windows (win32):

                      POSIX (Linux, WSL)               win32
  file lock           fcntl.flock                      msvcrt.locking (byte 0)
  process facts       /proc/<pid>/{stat,cmdline,exe}   Win32 API through ctypes
  engine spawn        own session (setsid)             own hidden console (CREATE_NO_WINDOW)
  detached helper     double fork (tools._detached)    DETACHED-style spawn, out of the caller's job
  graceful stop       SIGINT to the process group      Ctrl+C on the engine's own console
  hard stop           SIGKILL to the process group     taskkill /T /F (the process tree)
  port listener       ss                               netstat -ano

Standard library only. Every query returns an empty value instead of raising.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

IS_WIN = sys.platform == "win32"

if IS_WIN:
    import ctypes
    import msvcrt
    from ctypes import wintypes
else:
    import fcntl

# Name of the graceful stop, for log lines ("SIGINT group pid 123").
INTERRUPT = "Ctrl+C" if IS_WIN else "SIGINT"
HARD_KILL = "taskkill /F" if IS_WIN else "SIGKILL"

# Process creation flags (0 on POSIX so callers can pass them unconditionally).
CREATE_NEW_PROCESS_GROUP = 0x00000200 if IS_WIN else 0
CREATE_BREAKAWAY_FROM_JOB = 0x01000000 if IS_WIN else 0
CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0


# ------------------------------------------------------------------ file locks

def lock(fd: int, blocking: bool = True) -> bool:
    """Exclusive lock on an open file descriptor. The OS drops it when the
    holder dies. Non-blocking: False when someone else holds it."""
    if not IS_WIN:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            return True
        except OSError:
            if blocking:
                raise
            return False
    while True:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            if not blocking:
                return False
            time.sleep(0.05)


def unlock(fd: int) -> None:
    if not IS_WIN:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def replace(src, dst, timeout_s: float = 2.0) -> None:
    """os.replace that rides out Windows sharing violations: there a file that
    another process has open (a UI reading state.json) cannot be replaced for
    a moment. POSIX: plain os.replace."""
    if not IS_WIN:
        os.replace(src, dst)
        return
    deadline = time.time() + timeout_s
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.time() >= deadline:
                raise
            time.sleep(0.05)


# --------------------------------------------------------------- win32 binding

if IS_WIN:
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)

    _PROCESS_TERMINATE = 0x0001
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _SYNCHRONIZE = 0x00100000
    _WAIT_TIMEOUT = 0x102
    _STILL_ACTIVE = 259
    _ERROR_ACCESS_DENIED = 5
    _PROCESS_COMMAND_LINE_INFORMATION = 60

    class _UNICODE_STRING(ctypes.Structure):
        _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                    ("Buffer", ctypes.c_void_p)]

    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                ctypes.POINTER(wintypes.DWORD)]
    _k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.LocalFree.argtypes = [ctypes.c_void_p]
    _k32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
    _k32.GetConsoleWindow.restype = ctypes.c_void_p
    _ntdll.NtQueryInformationProcess.restype = ctypes.c_long
    _ntdll.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, ctypes.c_ulong, ctypes.c_void_p,
                                                 ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
    _shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    _shell32.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]

    def _open(pid, access: int):
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return None
        if pid <= 0:
            return None
        return _k32.OpenProcess(access, False, pid) or None

    def _win_alive(pid) -> bool:
        h = _open(pid, _SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION)
        if h:
            try:
                return _k32.WaitForSingleObject(h, 0) == _WAIT_TIMEOUT
            finally:
                _k32.CloseHandle(h)
        if ctypes.get_last_error() != _ERROR_ACCESS_DENIED:
            return False  # no such process
        h = _open(pid, _PROCESS_QUERY_LIMITED_INFORMATION)
        if not h:
            return True  # it exists, we just may not look at it (another user's)
        try:
            code = wintypes.DWORD()
            return bool(_k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == _STILL_ACTIVE
        finally:
            _k32.CloseHandle(h)

    def _win_start(pid) -> int | None:
        h = _open(pid, _PROCESS_QUERY_LIMITED_INFORMATION)
        if not h:
            return None
        try:
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            if not _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                return None
            return (c.dwHighDateTime << 32) | c.dwLowDateTime
        finally:
            _k32.CloseHandle(h)

    def _win_exe(pid) -> str:
        h = _open(pid, _PROCESS_QUERY_LIMITED_INFORMATION)
        if not h:
            return ""
        try:
            size = wintypes.DWORD(32768)
            buf = ctypes.create_unicode_buffer(size.value)
            if not _k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return ""
            return buf.value
        finally:
            _k32.CloseHandle(h)

    def split_cmdline(cmd: str) -> list[str]:
        """Windows command line -> argv, the way the C runtime splits it."""
        if not cmd:
            return []
        n = ctypes.c_int(0)
        arr = _shell32.CommandLineToArgvW(cmd, ctypes.byref(n))
        if not arr:
            return cmd.split()
        try:
            return [arr[i] for i in range(n.value)]
        finally:
            _k32.LocalFree(ctypes.cast(arr, ctypes.c_void_p))

    def _win_argv(pid) -> list[str]:
        h = _open(pid, _PROCESS_QUERY_LIMITED_INFORMATION)
        if not h:
            return []
        try:
            need = ctypes.c_ulong(0)
            _ntdll.NtQueryInformationProcess(h, _PROCESS_COMMAND_LINE_INFORMATION, None, 0, ctypes.byref(need))
            buf = ctypes.create_string_buffer(max(int(need.value), ctypes.sizeof(_UNICODE_STRING)) + 64)
            st = _ntdll.NtQueryInformationProcess(h, _PROCESS_COMMAND_LINE_INFORMATION, buf, len(buf),
                                                  ctypes.byref(need))
            if st < 0:
                return []
            us = _UNICODE_STRING.from_buffer(buf)
            if not us.Buffer or not us.Length:
                return []
            return split_cmdline(ctypes.wstring_at(us.Buffer, us.Length // 2))
        finally:
            _k32.CloseHandle(h)

    def _win_terminate(pid) -> bool:
        h = _open(pid, _PROCESS_TERMINATE)
        if not h:
            return False
        try:
            return bool(_k32.TerminateProcess(h, 1))
        finally:
            _k32.CloseHandle(h)


# --------------------------------------------------------------- process facts

def _proc_stat(pid) -> list[str]:
    """Fields of /proc/<pid>/stat after the command name: [state, ppid, ...]."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text()
    except (OSError, ValueError, TypeError):
        return []
    return raw.rsplit(")", 1)[-1].split()


def proc_stat(pid) -> list[str]:
    """POSIX /proc stat fields; [] on win32 (no such file)."""
    return [] if IS_WIN else _proc_stat(pid)


def proc_start(pid) -> int | None:
    """Start time of a process, to tell a recycled pid from the one we
    recorded. Linux: clock ticks since boot; win32: creation FILETIME. Only
    ever compared with a value read the same way on the same machine."""
    if IS_WIN:
        return _win_start(pid)
    try:
        return int(_proc_stat(pid)[19])
    except (IndexError, ValueError):
        return None


def pid_alive(pid, start=None) -> bool:
    """True for a live process. A zombie counts as dead (a long-lived parent
    may not have reaped it yet; on win32 an exited process whose handle is
    still open). With `start`, it must also be the process recorded then."""
    try:
        if int(pid) <= 0:
            return False
    except (TypeError, ValueError):
        return False
    if IS_WIN:
        if not _win_alive(pid):
            return False
    else:
        stat = _proc_stat(pid)
        if not stat or stat[0] in ("Z", "X"):
            return False
    if start:
        cur = proc_start(pid)
        return cur is None or int(start) == cur
    return True


def proc_argv(pid) -> list[str]:
    if IS_WIN:
        return _win_argv(pid)
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, ValueError, TypeError):
        return []
    return [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]


def proc_exe(pid) -> str:
    """Full path of the process' executable, or ''."""
    if IS_WIN:
        return _win_exe(pid)
    try:
        return os.readlink(f"/proc/{int(pid)}/exe")
    except (OSError, ValueError, TypeError):
        return ""


def proc_cgroup(pid) -> str:
    """cgroup path of a process (cgroup v2 '0::/path', else the last hierarchy).
    '' where there are no cgroups (win32)."""
    if IS_WIN:
        return ""
    try:
        lines = Path(f"/proc/{int(pid)}/cgroup").read_text().splitlines()
    except (OSError, ValueError, TypeError):
        return ""
    for line in lines:
        if line.startswith("0::"):
            return line[3:]
    return lines[-1].split(":", 2)[-1] if lines else ""


def exe_base(path: str) -> str:
    """Comparable executable name: basename; on win32 also without '.exe' and
    lower-cased (llama-server.exe == llama-server == LLAMA-SERVER.EXE)."""
    b = os.path.basename(str(path or "").rstrip("\\/"))
    if IS_WIN:
        b = b.lower()
        if b.endswith(".exe"):
            b = b[:-4]
    return b


def exe_candidates(name: str) -> tuple[str, ...]:
    """File names an executable may have here (win32 adds '.exe')."""
    if IS_WIN and not name.lower().endswith(".exe"):
        return (name + ".exe", name)
    return (name,)


# ---------------------------------------------------------------- port lookup

def _netstat_listener(port: int) -> int | None:
    """PID listening on a local TCP port, from `netstat -ano`. The state
    column is localised (LISTENING / ESCUCHANDO ...), so a listener is told by
    its foreign address ending in ':0'."""
    for proto in ("TCP", "TCPv6"):
        try:
            r = subprocess.run(["netstat", "-ano", "-p", proto], capture_output=True, text=True,
                               errors="replace", timeout=10, creationflags=CREATE_NO_WINDOW)
        except Exception:  # noqa: BLE001
            continue
        for line in (r.stdout or "").splitlines():
            parts = line.split()
            if len(parts) < 5 or not parts[0].upper().startswith("TCP"):
                continue
            local, foreign, pid = parts[1], parts[2], parts[-1]
            if local.rsplit(":", 1)[-1] == str(port) and foreign.rsplit(":", 1)[-1] in ("0", "*") \
                    and pid.isdigit() and int(pid) > 0:
                return int(pid)
    return None


def listener_pid(port: int) -> int | None:
    """PID listening on a local TCP port via the OS tool (ss / netstat), or
    None when the tool is missing or nobody listens."""
    if IS_WIN:
        return _netstat_listener(port)
    ss = shutil.which("ss")
    if not ss:
        return None
    try:
        r = subprocess.run([ss, "-ltnpH", f"sport = :{port}"], capture_output=True, text=True, timeout=5)
    except Exception:  # noqa: BLE001
        return None
    import re
    m = re.search(r"pid=(\d+)", r.stdout or "")
    return int(m.group(1)) if m else None


def all_pids() -> list[int]:
    """Every pid we can enumerate (POSIX /proc only; win32 has netstat)."""
    if IS_WIN:
        return []
    try:
        return [int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit()]
    except OSError:
        return []


# ------------------------------------------------------------------ spawning

def no_window() -> dict:
    """subprocess kwargs so a console tool (nvidia-smi, netstat, the engine's
    --help) does not flash a window on win32. {} on POSIX."""
    return {"creationflags": CREATE_NO_WINDOW} if IS_WIN else {}


def popen_session(cmd: list[str], **kw) -> subprocess.Popen:
    """Start a long-lived engine process detached from the caller's signals.

    POSIX: its own session (setsid), so SIGINT to its group reaches it and
    its children only. win32: its own hidden console (CREATE_NO_WINDOW), so a
    console Ctrl+C reaches it and its children only, and out of the caller's
    job object when the job allows it, so closing the gateway does not take
    the loaded model with it."""
    if not IS_WIN:
        return subprocess.Popen(cmd, start_new_session=True, **kw)
    flags = CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB
    try:
        return subprocess.Popen(cmd, creationflags=flags, **kw)
    except PermissionError:  # the job forbids breakaway: stay in it
        return subprocess.Popen(cmd, creationflags=CREATE_NO_WINDOW, **kw)


# Popen objects of the detached helpers: kept so their handles close quietly
# once they exit (a dropped Popen of a live process warns), pruned on each spawn.
_DETACHED: list = []


def spawn_detached_win(cmd: list[str], log_path, cwd, env: dict) -> int | None:
    """win32 counterpart of the double fork: a helper that is not tied to the
    caller (own hidden console, out of the caller's job when allowed, no
    inherited handles but its log). Returns its pid."""
    _DETACHED[:] = [p for p in _DETACHED if p.poll() is None]
    with open(log_path, "ab") as lf:
        proc = popen_session(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                             cwd=str(cwd), env=env, close_fds=True)
    _DETACHED.append(proc)
    return proc.pid


def has_console() -> bool:
    """win32: is this process attached to a console? (A console program it
    starts without CREATE_NO_WINDOW would otherwise open a visible window.)
    Always True on POSIX."""
    if not IS_WIN:
        return True
    try:
        return bool(_k32.GetConsoleWindow())
    except Exception:  # noqa: BLE001
        return False


def enable_ctrl_c() -> None:
    """win32: undo an inherited 'ignore Ctrl+C' (CREATE_NEW_PROCESS_GROUP in
    an ancestor sets it, and children inherit it), so the engines this
    process starts can be stopped gracefully. No-op on POSIX."""
    if IS_WIN:
        try:
            _k32.SetConsoleCtrlHandler(None, False)
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------ stopping

# Run in a throw-away interpreter: attaching to another console means leaving
# our own, which the caller must keep. The helper ignores the event itself.
_WIN_CTRL_C = r"""
import ctypes, sys
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.FreeConsole()
if not k.AttachConsole(int(sys.argv[1])):
    sys.exit(2)
k.SetConsoleCtrlHandler(None, True)
sys.exit(0 if k.GenerateConsoleCtrlEvent(0, 0) else 3)
"""


def interrupt(pid: int, group: bool) -> bool:
    """Ask a server to shut down cleanly (llama-server does on SIGINT/Ctrl+C).

    POSIX: SIGINT to its process group when it leads one (we started it with
    its own session), else to the pid. win32: Ctrl+C to every process on its
    console, which only works for a process with its own console (group=True:
    one SMP started); returns False when no graceful path exists, so the
    caller goes straight to kill_hard. Raises ProcessLookupError /
    PermissionError like os.kill on POSIX."""
    if not IS_WIN:
        if group:
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGINT)
                    return True
            except OSError:
                pass
        os.kill(pid, signal.SIGINT)
        return True
    if not group:
        return False  # its console may be the user's terminal: never Ctrl+C a whole terminal
    exe = sys.executable or "python"
    try:
        r = subprocess.run([exe, "-I", "-c", _WIN_CTRL_C, str(int(pid))], capture_output=True,
                           timeout=15, creationflags=CREATE_NO_WINDOW)
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0


def kill_hard(pid: int, group: bool) -> None:
    """Force a process (group=True: with its whole tree) down.

    POSIX: SIGKILL to its process group when it leads one, else to the pid.
    win32: `taskkill /T /F` for the tree, TerminateProcess for one pid."""
    if not IS_WIN:
        if group:
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
                    return
            except OSError:
                pass
        os.kill(pid, signal.SIGKILL)
        return
    if group:
        try:
            r = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True,
                               timeout=20, creationflags=CREATE_NO_WINDOW)
            if r.returncode == 0:
                return
        except Exception:  # noqa: BLE001
            pass
    if not _win_terminate(pid) and pid_alive(pid):
        raise PermissionError(f"cannot terminate pid {pid}")


# ------------------------------------------------------------------ environment

# Variables a Windows program needs to start at all (Winsock needs SYSTEMROOT,
# CUDA needs the program dirs, Python needs the profile dirs).
WIN_ENV_KEEP = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP",
                "USERPROFILE", "USERNAME", "USERDOMAIN", "HOMEDRIVE", "HOMEPATH", "APPDATA",
                "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432",
                "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)", "COMMONPROGRAMW6432", "ALLUSERSPROFILE",
                "PUBLIC", "COMPUTERNAME", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
                "PROCESSOR_IDENTIFIER", "OS", "DRIVERDATA")
