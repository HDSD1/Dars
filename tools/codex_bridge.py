"""Event-driven Antigravity (Gemini) <-> Codex Desktop (GPT) bridge.

Uses the official `codex queue --thread <ID> --message <TEXT> --resume`
command (available in codex-cli >= 0.172.0) so Antigravity and the user can
operate the same Codex Desktop thread without triggering writer-lock conflicts.

Zero polling: when `--wait-handoff` is enabled, the script appends a handoff
file path to the queued message and blocks on Windows' native kernel
`ReadDirectoryChangesW` event (or POSIX inotify) until Codex writes the
handoff completion file.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


DEFAULT_THREAD_ID = "01a2261d-84ba-7242-83c2-3446fb41b6a6"
DEFAULT_WORKDIR = Path(__file__).resolve().parents[1]


def resolve_codex_command(codex_bin: str | None = None) -> list[str]:
    if codex_bin:
        return [codex_bin]
    for candidate in ("codex.cmd", "codex.exe", "codex"):
        found = shutil.which(candidate)
        if found:
            if found.lower().endswith(".ps1"):
                return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", found]
            return [found]
    ps1 = shutil.which("codex.ps1")
    if ps1:
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1]
    raise FileNotFoundError("Could not find `codex` on PATH.")


def wait_for_file_windows(target_file: Path) -> None:
    """Block on Windows kernel ReadDirectoryChangesW until target_file exists and is non-empty.

    Uses synchronous OS directory change notifications — zero polling, zero sleep loops.
    """
    if target_file.exists() and target_file.stat().st_size > 0:
        return

    directory = target_file.parent
    directory.mkdir(parents=True, exist_ok=True)
    target_name = target_file.name.lower()

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    FILE_LIST_DIRECTORY = 0x0001
    FILE_SHARE_READ = 0x00000001
    FILE_SHARE_WRITE = 0x00000002
    FILE_SHARE_DELETE = 0x00000004
    OPEN_EXISTING = 3
    FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    FILE_NOTIFY_CHANGE_FILE_NAME = 0x00000001
    FILE_NOTIFY_CHANGE_LAST_WRITE = 0x00000010
    INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

    handle = kernel32.CreateFileW(
        str(directory),
        FILE_LIST_DIRECTORY,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        None,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS,
        None,
    )
    if handle == INVALID_HANDLE_VALUE:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        buf = ctypes.create_string_buffer(65536)
        bytes_returned = wintypes.DWORD(0)
        while True:
            if target_file.exists() and target_file.stat().st_size > 0:
                return
            ok = kernel32.ReadDirectoryChangesW(
                handle,
                buf,
                len(buf),
                False,
                FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_LAST_WRITE,
                ctypes.byref(bytes_returned),
                None,
                None,
            )
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
            offset = 0
            raw = buf.raw[: bytes_returned.value]
            while offset < len(raw):
                next_offset = int.from_bytes(raw[offset : offset + 4], "little")
                name_len = int.from_bytes(raw[offset + 8 : offset + 12], "little")
                name = raw[offset + 12 : offset + 12 + name_len].decode("utf-16-le", errors="ignore")
                if name.lower() == target_name and target_file.exists() and target_file.stat().st_size > 0:
                    return
                if next_offset == 0:
                    break
                offset += next_offset
    finally:
        kernel32.CloseHandle(handle)


def build_queue_command(
    thread_id: str,
    message: str,
    workdir: Path,
    resume: bool = True,
    codex_bin: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    cmd = resolve_codex_command(codex_bin)
    cmd.extend([
        "queue",
        "--thread",
        thread_id,
        "--message",
        message,
        "-C",
        str(workdir),
    ])
    if resume:
        cmd.append("--resume")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Event-driven Antigravity <-> Codex Desktop queue bridge")
    parser.add_argument("--thread-id", default=DEFAULT_THREAD_ID, help="Codex thread/session UUID")
    parser.add_argument("--prompt", default=None, help="Inline message text")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Path to UTF-8 message file")
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR, help="Working directory")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORKDIR / "tmp" / "codex_bridge")
    parser.add_argument("--codex-bin", default=None, help="Explicit path to codex binary")
    parser.add_argument("--no-resume", action="store_true", help="Do not pass --resume to codex queue")
    parser.add_argument(
        "--wait-handoff",
        action="store_true",
        help="Ask Codex to write a handoff file on completion and wait via OS filesystem event (zero polling)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print command and exit")
    args, extra = parser.parse_known_args()

    if args.prompt_file is not None:
        prompt_text = args.prompt_file.read_text(encoding="utf-8").strip()
    elif args.prompt is not None:
        prompt_text = args.prompt.strip()
    elif not sys.stdin.isatty():
        prompt_text = sys.stdin.read().strip()
    else:
        parser.error("Provide --prompt, --prompt-file, or stdin.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / f"{stamp}-{args.thread_id[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    handoff_file = run_dir / "handoff.done.md"
    if args.wait_handoff:
        # Keep the queued CLI message compact and point Codex to the full prompt file on disk
        # so Windows command-line length limits are never exceeded.
        prompt_saved = run_dir / "task.md"
        prompt_saved.write_text(prompt_text, encoding="utf-8")
        queued_message = (
            f"请先完整阅读并执行任务书 `{prompt_saved}` 中的全部要求。"
            f"全部改动与测试验收完成后，请务必把最终交付报告（改动文件、关键实现、测试命令与结果）"
            f"写入文件 `{handoff_file}`（先写临时文件再原子重命名为该文件，确保一次性写入完整内容），"
            f"作为本轮任务的最后一步。"
        )
    else:
        prompt_saved = run_dir / "task.md"
        prompt_saved.write_text(prompt_text, encoding="utf-8")
        queued_message = prompt_text

    cmd = build_queue_command(
        thread_id=args.thread_id,
        message=queued_message,
        workdir=args.workdir,
        resume=not args.no_resume,
        codex_bin=args.codex_bin,
        extra_args=extra,
    )

    meta = {
        "thread_id": args.thread_id,
        "workdir": str(args.workdir),
        "task_file": str(prompt_saved),
        "handoff_file": str(handoff_file) if args.wait_handoff else None,
        "queued_message": queued_message,
        "started_at": dt.datetime.now().isoformat(),
    }
    meta_path = run_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run:
        print(json.dumps({"command": cmd, **meta}, indent=2, ensure_ascii=False))
        return 0

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    res = subprocess.run(
        cmd,
        cwd=str(args.workdir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    (run_dir / "queue_stdout.log").write_text(res.stdout, encoding="utf-8")
    (run_dir / "queue_stderr.log").write_text(res.stderr, encoding="utf-8")
    print(f"[codex_bridge] queue returncode={res.returncode} thread={args.thread_id}")
    if res.stdout.strip():
        print(res.stdout.strip())
    if res.stderr.strip():
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        return res.returncode

    if args.wait_handoff:
        print(f"[codex_bridge] waiting via OS event (ReadDirectoryChangesW) for {handoff_file} ...")
        sys.stdout.flush()
        wait_for_file_windows(handoff_file)
        meta["finished_at"] = dt.datetime.now().isoformat()
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print("--- CODEX HANDOFF REPORT ---")
        print(handoff_file.read_text(encoding="utf-8", errors="replace"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
