#!/usr/bin/env python3
"""
frost-report.py — 排程行程回報工具 for frost-scheduler

讀取 ~/.frost-scheduler/ 中的 state.json、schedule.json 及 ack 目錄，
產出格式化的任務執行回報。

Usage:
    python3 frost-report.py                   # 今日執行任務（預設）
    python3 frost-report.py --today           # 今日執行任務
    python3 frost-report.py --recent [N]      # 最近 N 小時（預設 24）
    python3 frost-report.py --all             # 所有任務完整狀態
    python3 frost-report.py --task <id>       # 單一任務詳細
    python3 frost-report.py --log [N]         # 最後 N 行日誌（預設 50）
    python3 frost-report.py --summary         # 精簡摘要（一行一任務）

Environment variables:
    FROST_SCHEDULER_CONFIG  — Config directory (default: ~/.frost-scheduler/)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Config paths ──────────────────────────────────────────────────────────────

CONFIG_DIR = Path(
    os.environ.get("FROST_SCHEDULER_CONFIG", os.path.expanduser("~/.frost-scheduler"))
)
SCHEDULE_FILE  = CONFIG_DIR / "schedule.json"
STATE_FILE     = CONFIG_DIR / "state.json"
ACK_DIR        = CONFIG_DIR / "ack"
LOG_FILE       = CONFIG_DIR / "frost-scheduler.log"
HEARTBEAT_FILE = CONFIG_DIR / "heartbeat.json"


# ── ANSI helpers ──────────────────────────────────────────────────────────────

def _c(t, code): return f"\033[{code}m{t}\033[0m"
G  = lambda t: _c(t, "32")   # green
R  = lambda t: _c(t, "31")   # red
Y  = lambda t: _c(t, "33")   # yellow
C  = lambda t: _c(t, "36")   # cyan
B  = lambda t: _c(t, "1")    # bold
D  = lambda t: _c(t, "2")    # dim


# ── Data loaders ──────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_state() -> dict:
    return _load_json(STATE_FILE)


def _load_schedule() -> dict:
    return _load_json(SCHEDULE_FILE)


def _load_ack_status() -> Dict[str, dict]:
    """Return {task_id: {state, age_sec}} for each file in ack dir."""
    result: Dict[str, dict] = {}
    if not ACK_DIR.exists():
        return result
    for f in ACK_DIR.iterdir():
        if f.suffix not in (".ack", ".pending"):
            continue
        task_id = f.stem
        age_sec = time.time() - f.stat().st_mtime
        result[task_id] = {
            "state": f.suffix[1:],   # "ack" or "pending"
            "age_sec": age_sec,
        }
    return result


def _load_heartbeat() -> Optional[dict]:
    if not HEARTBEAT_FILE.exists():
        return None
    return _load_json(HEARTBEAT_FILE)


def _read_log_tail(n: int) -> List[str]:
    if not LOG_FILE.exists():
        return []
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:] if n > 0 else lines
    except Exception:
        return []


# ── Formatters ────────────────────────────────────────────────────────────────

def _fmt_age(dt_iso: Optional[str]) -> str:
    if not dt_iso:
        return D("—")
    try:
        dt = datetime.fromisoformat(dt_iso)
        secs = (datetime.now() - dt).total_seconds()
        if secs < 0:
            return dt.strftime("%H:%M:%S")
        if secs < 60:
            return f"{secs:.0f}s 前"
        if secs < 3600:
            return f"{secs/60:.0f}m 前"
        if secs < 86400:
            return f"{secs/3600:.1f}h 前"
        return f"{secs/86400:.1f}d 前"
    except Exception:
        return dt_iso[:19]


def _fmt_ts(dt_iso: Optional[str]) -> str:
    if not dt_iso:
        return D("—")
    try:
        return datetime.fromisoformat(dt_iso).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(dt_iso)[:19]


def _fmt_success(ok: Optional[bool]) -> str:
    if ok is True:  return G("✓ 成功")
    if ok is False: return R("✗ 失敗")
    return D("?")


def _fmt_ack(ack_info: Optional[dict]) -> str:
    if not ack_info:
        return D("—")
    state = ack_info["state"]
    age   = ack_info["age_sec"]
    age_s = (f"{age:.0f}s" if age < 60 else
             f"{age/60:.0f}m" if age < 3600 else
             f"{age/3600:.1f}h")
    if state == "ack":
        return G(f"已確認 ({age_s} 前)")
    else:
        return Y(f"待確認 ({age_s})")


def _schedule_str(sched: dict) -> str:
    stype = sched.get("type", "?")
    if stype == "daily":
        return f"每日 {sched.get('time', '?')}"
    if stype == "weekly":
        day_zh = {
            "monday": "週一", "tuesday": "週二", "wednesday": "週三",
            "thursday": "週四", "friday": "週五", "saturday": "週六", "sunday": "週日",
        }.get(sched.get("day", "").lower(), sched.get("day", "?"))
        return f"每週{day_zh} {sched.get('time', '?')}"
    if stype == "interval":
        h = sched.get("hours", 0)
        m = sched.get("minutes", 0)
        parts = []
        if h: parts.append(f"{h}h")
        if m: parts.append(f"{m}m")
        s = "每 " + "".join(parts) if parts else "interval"
        sa = sched.get("start_after")
        sb = sched.get("stop_before")
        if sa or sb:
            s += f" ({sa or '00:00'}–{sb or '24:00'})"
        return s
    if stype == "monthly":
        return f"每月 {sched.get('day_of_month', '?')} 日 {sched.get('time', '?')}"
    return stype


def _task_type(task: dict) -> str:
    parts = []
    if task.get("command"):                              parts.append("AI")
    if task.get("script") or task.get("script_shell"):  parts.append("腳本")
    return "+".join(parts) or "?"


# ── Filter helpers ────────────────────────────────────────────────────────────

def _ran_within(last_run: Optional[str], hours: float) -> bool:
    if not last_run:
        return False
    try:
        dt = datetime.fromisoformat(last_run)
        return (datetime.now() - dt).total_seconds() <= hours * 3600
    except Exception:
        return False


def _ran_today(last_run: Optional[str]) -> bool:
    if not last_run:
        return False
    try:
        return datetime.fromisoformat(last_run).date() == datetime.now().date()
    except Exception:
        return False


# ── Daemon status banner ──────────────────────────────────────────────────────

def _print_daemon_status():
    hb = _load_heartbeat()
    if not hb:
        print(f"  {Y('⚠ 找不到 heartbeat — 排程器可能未在執行')}")
        return
    pid = hb.get("pid", "?")
    ts  = hb.get("timestamp", "")
    age = (datetime.now() - datetime.fromisoformat(ts)).total_seconds() if ts else None
    started = hb.get("started", "")

    if age is None or age > 120:
        status = R("⚠ 可能已停止")
        age_s  = f"({age:.0f}s 前)" if age else ""
    else:
        status = G("● 運行中")
        age_s  = f"(heartbeat {age:.0f}s 前)"

    print(f"  排程器狀態  : {status}  PID {pid}  {age_s}")
    if started:
        print(f"  啟動時間    : {_fmt_ts(started)}")


# ── Single task detail ────────────────────────────────────────────────────────

def print_task_detail(task_id: str):
    schedule_data = _load_schedule()
    state         = _load_state()
    ack_statuses  = _load_ack_status()

    task = next((t for t in schedule_data.get("tasks", []) if t["id"] == task_id), None)
    if not task:
        print(f"{R('找不到任務:')} {task_id}")
        sys.exit(1)

    ts   = state.get("tasks", {}).get(task_id, {})
    ack  = ack_statuses.get(task_id)

    print()
    print(B("═" * 60))
    print(B(f"  任務詳情: {task_id}"))
    print(B("─" * 60))
    print(f"  描述        : {task.get('description', D('—'))}")
    print(f"  啟用狀態    : {G('啟用') if task.get('enabled', True) else R('停用')}")
    print(f"  任務類型    : {_task_type(task)}")
    print(f"  排程        : {_schedule_str(task.get('schedule', {}))}")
    if task.get("command"):
        cmd_preview = task["command"][:80] + ("…" if len(task["command"]) > 80 else "")
        print(f"  AI 指令     : {D(cmd_preview)}")
    if task.get("script"):
        print(f"  腳本        : {task['script']}")
    if task.get("script_shell"):
        sh = str(task["script_shell"])
        print(f"  Shell 指令  : {D(sh[:80] + ('…' if len(sh) > 80 else ''))}")
    print()
    print(f"  上次執行    : {_fmt_ts(ts.get('last_run'))}  ({_fmt_age(ts.get('last_run'))})")
    print(f"  上次結果    : {_fmt_success(ts.get('last_success'))}")
    print(f"  執行次數    : {ts.get('run_count', 0)}")
    print(f"  失敗次數    : {ts.get('fail_count', 0)}")
    if ts.get("run_count"):
        ok_rate = 1 - (ts.get("fail_count", 0) / ts["run_count"])
        print(f"  成功率      : {G(f'{ok_rate:.1%}') if ok_rate >= 0.8 else Y(f'{ok_rate:.1%}')}")
    print(f"  Ack 狀態    : {_fmt_ack(ack)}")
    print()
    print(B("═" * 60))


# ── Full report for a list of tasks ──────────────────────────────────────────

def print_report(tasks_data: List[dict], state: dict, ack_statuses: dict,
                 title: str, verbose: bool = True):
    if not tasks_data:
        print(f"\n  {Y('此條件下無任務記錄。')}\n")
        return

    print()
    print(B("═" * 80))
    print(B(f"  📋 {title}"))
    _print_daemon_status()
    print(B("─" * 80))

    for task in tasks_data:
        tid = task["id"]
        ts  = state.get("tasks", {}).get(tid, {})
        ack = ack_statuses.get(tid)
        enabled = task.get("enabled", True)

        status_icon = G("●") if enabled else D("○")
        last_ok = ts.get("last_success")
        result_icon = (G("✓") if last_ok is True else
                       R("✗") if last_ok is False else D("—"))

        print(f"\n  {status_icon} {B(tid)}")
        print(f"    {D('描述')}  : {task.get('description', D('—'))}")
        print(f"    {D('排程')}  : {_schedule_str(task.get('schedule', {}))}"
              f"  [{_task_type(task)}]")
        if ts.get("last_run"):
            print(f"    {D('執行')}  : {result_icon}  {_fmt_ts(ts['last_run'])}"
                  f"  {D(_fmt_age(ts['last_run']))}")
            run_c  = ts.get("run_count", 0)
            fail_c = ts.get("fail_count", 0)
            ok_c   = run_c - fail_c
            ok_s   = G(str(ok_c)) if fail_c == 0 else (Y(str(ok_c)) if fail_c < run_c else R(str(ok_c)))
            print(f"    {D('統計')}  : 共 {run_c} 次  成功 {ok_s}  失敗 {R(str(fail_c)) if fail_c else D('0')}")
        else:
            print(f"    {D('執行')}  : {D('尚未執行')}")

        if ack:
            print(f"    {D('Ack')}   : {_fmt_ack(ack)}")

        if verbose and not enabled:
            print(f"    {D('(任務已停用)')}")

    print()
    print(B("═" * 80))


# ── Summary table (one line per task) ────────────────────────────────────────

def print_summary(schedule_data: dict, state: dict, ack_statuses: dict):
    tasks = schedule_data.get("tasks", [])
    if not tasks:
        print(f"\n  {Y('找不到任務配置。')}\n")
        return

    print()
    print(B("═" * 100))
    print(B("  📊 排程行程摘要"))
    _print_daemon_status()
    print(B("─" * 100))
    print(f"  {'':1}{'任務 ID':<28} {'類型':<6} {'排程':<22} {'上次執行':<20} {'成功/總數':>9}  {'最後結果'}")
    print(f"  {'─'*28} {'─'*6} {'─'*22} {'─'*20} {'─'*9}  {'─'*8}")

    now = datetime.now()
    for task in tasks:
        tid     = task["id"]
        ts      = state.get("tasks", {}).get(tid, {})
        enabled = task.get("enabled", True)
        en_mark = " " if enabled else D("~")

        run_c  = ts.get("run_count", 0)
        fail_c = ts.get("fail_count", 0)
        ok_c   = run_c - fail_c
        counts = f"{ok_c}/{run_c}" if run_c else D("0/0")

        last_ok = ts.get("last_success")
        res     = G("✓") if last_ok is True else (R("✗") if last_ok is False else D("—"))

        last_s = _fmt_ts(ts.get("last_run")) if ts.get("last_run") else D("—")

        print(f"  {en_mark}{tid:<28} {_task_type(task):<6} {_schedule_str(task.get('schedule',{})):<22}"
              f" {last_s:<20} {counts:>9}  {res}")

    total   = len(tasks)
    ran     = sum(1 for t in tasks if state.get("tasks", {}).get(t["id"], {}).get("last_run"))
    enabled = sum(1 for t in tasks if t.get("enabled", True))
    print()
    print(f"  合計 {total} 個任務  已啟用 {G(str(enabled))}  曾執行 {C(str(ran))}")
    print(B("═" * 100))


# ── Log tail ──────────────────────────────────────────────────────────────────

def print_log(n: int):
    lines = _read_log_tail(n)
    if not lines:
        print(f"\n  {Y(f'找不到日誌或日誌為空: {LOG_FILE}')}\n")
        return

    print()
    print(B(f"  📜 日誌 (最後 {len(lines)} 行)  ─  {LOG_FILE}"))
    print(B("─" * 70))
    for line in lines:
        # Color-code by keyword
        if "ERROR" in line or "error" in line or "fail" in line.lower():
            print(f"  {R(line)}")
        elif "Executing:" in line or "Queued:" in line:
            print(f"  {G(line)}")
        elif "WARNING" in line or "Skipped" in line or "stale" in line:
            print(f"  {Y(line)}")
        elif "starting" in line or "stopped" in line or "Signal" in line:
            print(f"  {C(line)}")
        else:
            print(f"  {D(line)}")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="frost-report",
        description="frost-scheduler — 排程行程回報工具",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--today",   action="store_true",
                       help="今日執行的任務（預設）")
    group.add_argument("--recent",  metavar="N", nargs="?", const="24", type=str,
                       help="最近 N 小時內執行的任務（預設 24h）")
    group.add_argument("--all",     action="store_true",
                       help="所有任務完整狀態")
    group.add_argument("--task",    metavar="TASK_ID",
                       help="單一任務詳細回報")
    group.add_argument("--log",     metavar="N", nargs="?", const="50", type=str,
                       help="顯示最後 N 行日誌（預設 50）")
    group.add_argument("--summary", action="store_true",
                       help="精簡摘要表（一行一任務）")

    parser.add_argument("--no-ack", action="store_true",
                        help="略過 ack 狀態欄位")
    args = parser.parse_args()

    # ── Single-task detail ──
    if args.task:
        print_task_detail(args.task)
        return

    # ── Log tail ──
    if args.log is not None:
        try:
            n = int(args.log)
        except ValueError:
            print(f"日誌行數需為整數: {args.log}")
            sys.exit(1)
        print_log(n)
        return

    # ── Load shared data ──
    schedule_data = _load_schedule()
    state         = _load_state()
    ack_statuses  = {} if args.no_ack else _load_ack_status()
    all_tasks     = schedule_data.get("tasks", [])

    if not schedule_data:
        print(f"\n  {R('找不到排程配置:')} {SCHEDULE_FILE}")
        print(f"  請先執行 python install.py 或複製 schedule.example.json。\n")
        sys.exit(1)

    # ── Summary ──
    if args.summary:
        print_summary(schedule_data, state, ack_statuses)
        return

    # ── All tasks ──
    if args.all:
        print_report(
            all_tasks, state, ack_statuses,
            title=f"所有排程任務  [{len(all_tasks)} 個]",
            verbose=True,
        )
        return

    # ── Recent N hours ──
    if args.recent is not None:
        try:
            hours = float(args.recent)
        except ValueError:
            print(f"小時數需為數字: {args.recent}")
            sys.exit(1)
        target = [t for t in all_tasks
                  if _ran_within(state.get("tasks", {}).get(t["id"], {}).get("last_run"), hours)]
        print_report(
            target, state, ack_statuses,
            title=f"最近 {hours:.0f} 小時內執行的任務  [{len(target)} 筆]",
        )
        return

    # ── Default: today ──
    target = [t for t in all_tasks
              if _ran_today(state.get("tasks", {}).get(t["id"], {}).get("last_run"))]
    if not target and not args.today:
        # Fall back to summary if nothing ran today
        print_summary(schedule_data, state, ack_statuses)
        return

    print_report(
        target, state, ack_statuses,
        title=f"今日執行任務  [{datetime.now().strftime('%Y-%m-%d')}]  [{len(target)} 筆]",
    )


if __name__ == "__main__":
    main()
