#!/usr/bin/env python3
"""
frost-trader: session_report.py
讀取 ~/.frost-trader/sessions/ 中儲存的 paper trading session JSON，
產出格式化的執行回報。

Usage:
    python3 session_report.py                    # 列出所有 sessions
    python3 session_report.py --list             # 同上（明確）
    python3 session_report.py --yesterday        # 昨日 sessions 完整回報
    python3 session_report.py --today            # 今日 sessions 完整回報
    python3 session_report.py --date 2026-04-03  # 指定日期
    python3 session_report.py --id SESSION_ID    # 單一 session 詳細
    python3 session_report.py --compare          # 多 session 對比表
    python3 session_report.py --all              # 所有 session 完整回報
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional


# ── ANSI helpers ──────────────────────────────────────────────────────────────

def _c(t, code): return f"\033[{code}m{t}\033[0m"
G  = lambda t: _c(t, "32")
R  = lambda t: _c(t, "31")
Y  = lambda t: _c(t, "33")
C  = lambda t: _c(t, "36")
B  = lambda t: _c(t, "1")
D  = lambda t: _c(t, "2")

SESSIONS_DIR = Path(os.path.expanduser("~/.frost-trader/sessions"))


# ── I/O ───────────────────────────────────────────────────────────────────────

def _load_all() -> List[Dict]:
    if not SESSIONS_DIR.exists():
        return []
    sessions = []
    for f in sorted(SESSIONS_DIR.glob("*.json")):
        try:
            sessions.append(json.loads(f.read_text()))
        except Exception:
            pass
    return sessions


def _filter_by_date(sessions: List[Dict], target: date) -> List[Dict]:
    result = []
    for s in sessions:
        try:
            run_dt = datetime.fromisoformat(s["run_at"].replace("Z", "+00:00"))
            if run_dt.date() == target:
                result.append(s)
        except Exception:
            pass
    return result


# ── Formatters ────────────────────────────────────────────────────────────────

def _fmt_pnl(v: float, width: int = 10) -> str:
    sign = "+" if v >= 0 else ""
    s = f"{sign}${v:,.2f}"
    return G(f"{s:>{width}}") if v >= 0 else R(f"{s:>{width}}")

def _fmt_pct(v: float, width: int = 8) -> str:
    sign = "+" if v >= 0 else ""
    s = f"{sign}{v:.2%}"
    return G(f"{s:>{width}}") if v >= 0 else R(f"{s:>{width}}")

def _fmt_sharpe(v: float) -> str:
    s = f"{v:.3f}"
    return G(s) if v > 1 else (Y(s) if v >= 0 else R(s))

def _fmt_dd(v: float) -> str:
    s = f"{v:.2%}"
    return G(s) if v < 0.03 else (Y(s) if v < 0.08 else R(s))

def _fmt_pf(v) -> str:
    if v is None: return Y("∞")
    s = f"{v:.3f}"
    return G(s) if v >= 1.5 else (Y(s) if v >= 1.0 else R(s))

def _fmt_wr(v: float) -> str:
    s = f"{v:.2%}"
    return G(s) if v >= 0.5 else (Y(s) if v >= 0.4 else R(s))

def _signal_quality(reasons: Dict[str, int]) -> str:
    total = sum(reasons.values())
    if total == 0:
        return "N/A"
    tp = reasons.get("TAKE_PROFIT", 0)
    sl = reasons.get("STOP_LOSS", 0)
    sig = reasons.get("SIGNAL", 0)
    end = reasons.get("SESSION_END", 0)
    parts = []
    if sl:  parts.append(R(f"SL:{sl}({sl/total:.0%})"))
    if tp:  parts.append(G(f"TP:{tp}({tp/total:.0%})"))
    if sig: parts.append(Y(f"SIG:{sig}({sig/total:.0%})"))
    if end: parts.append(D(f"END:{end}({end/total:.0%})"))
    return "  ".join(parts)

def _regime_diagnosis(s: Dict) -> List[str]:
    """Produce strategy diagnosis notes from session data."""
    summary = s["summary"]
    reasons = s.get("exit_breakdown", {})
    cfg     = s.get("config", {})
    notes   = []

    wr  = summary["win_rate"]
    pf  = summary.get("profit_factor") or 0
    dd  = summary["max_drawdown"]
    sr  = summary["sharpe_ratio"]
    sl_pct = reasons.get("STOP_LOSS", 0) / max(summary["total_trades"], 1)
    avg_dur = (sum(t["duration_bars"] for t in s.get("trades", [])) /
               max(len(s.get("trades", [])), 1))
    interval = cfg.get("interval", "?")

    if sl_pct > 0.90:
        notes.append(R("⚠ >90% 停損出場 — ATR 停損倍數可能過小，或市場處於震盪狀態"))
    if wr < 0.35:
        notes.append(R("⚠ 勝率 <35% — 入場訊號過於敏感（buy_threshold 建議提高至 0.40+）"))
    if pf < 1.0 and pf > 0:
        notes.append(R("⚠ 獲利因子 <1 — 策略目前為負期望值，需調整停損/獲利比"))
    if dd > 0.10:
        notes.append(Y("⚠ 最大回撤 >10% — 單一幣種風險集中，建議降低 risk_per_trade"))
    if avg_dur <= 2 and interval in ("4h", "1d"):
        notes.append(Y(f"⚠ 平均持倉 {avg_dur:.1f} 根 ({interval}) — 持倉過短，可能受噪音驅動"))
    if sr > 1.5:
        notes.append(G("✓ Sharpe >1.5 — 風險調整後報酬良好"))
    if wr >= 0.50 and pf >= 1.5:
        notes.append(G("✓ 勝率 ≥50% 且獲利因子 ≥1.5 — 策略在此市場環境表現穩健"))
    if not notes:
        notes.append(D("— 無顯著異常，策略表現中性"))
    return notes


# ── Single session full report ────────────────────────────────────────────────

def print_session(s: Dict, verbose: bool = True):
    cfg     = s.get("config", {})
    summary = s["summary"]
    run_at  = s["run_at"][:19].replace("T", " ") + " UTC"
    syms    = ", ".join(cfg.get("symbols", []))
    interval = cfg.get("interval", "?")
    bars    = cfg.get("total_bars", "?")
    hours   = bars * {"1m": 1/60, "5m": 5/60, "15m": .25, "30m": .5,
                      "1h": 1, "4h": 4, "1d": 24}.get(interval, 1)

    print()
    print(B("═" * 70))
    print(B(f"  📋 SESSION: {s['session_id']}"))
    print(f"  執行時間 : {run_at}")
    print(f"  交易對   : {syms}")
    print(f"  時框/根數: {interval} × {bars} ({hours:.0f}h / {hours/24:.1f}d)")
    print(f"  起始資金 : ${cfg.get('initial_balance', 0):,.2f}   "
          f"風險/筆: {cfg.get('risk_per_trade', 0):.1%}   "
          f"最大持倉: {cfg.get('max_positions', '?')}")
    print(f"  停損/停利: ATR×{cfg.get('atr_stop_mult',1.5)} / ATR×{cfg.get('atr_stop_mult',1.5)*cfg.get('tp_mult',2)}   "
          f"訊號門檻: buy≥{cfg.get('buy_threshold','?')} sell≥{cfg.get('sell_threshold','?')}")
    print(B("─" * 70))

    # ── Performance table ──────────────────────────────────────────────────
    init  = summary["initial_balance"]
    final = summary["final_equity"]
    print(f"\n  {'起始資金':12s}: ${init:>12,.2f}")
    print(f"  {'最終淨值':12s}: {_fmt_pnl(final - init + init, 12)}")
    print(f"  {'總報酬':12s}: {_fmt_pct(summary['total_return'])}")
    print(f"  {'總損益':12s}: {_fmt_pnl(summary['total_pnl'])}")
    print()
    print(f"  {'總交易次數':12s}: {summary['total_trades']}")
    print(f"  {'獲利次數':12s}: {G(str(summary['winning_trades']))}")
    print(f"  {'虧損次數':12s}: {R(str(summary['losing_trades']))}")
    print(f"  {'勝率':12s}: {_fmt_wr(summary['win_rate'])}")
    print(f"  {'平均獲利':12s}: {_fmt_pnl(summary['avg_win'])}")
    print(f"  {'平均虧損':12s}: {_fmt_pnl(summary['avg_loss'])}")
    win  = summary["avg_win"]
    loss = abs(summary["avg_loss"])
    wlr  = win / loss if loss else float("inf")
    print(f"  {'盈虧比':12s}: {G(f'{wlr:.2f}x') if wlr >= 1 else R(f'{wlr:.2f}x')}")
    print(f"  {'獲利因子':12s}: {_fmt_pf(summary.get('profit_factor'))}")
    print(f"  {'最大回撤':12s}: {_fmt_dd(summary['max_drawdown'])}")
    print(f"  {'Sharpe':12s}: {_fmt_sharpe(summary['sharpe_ratio'])}")

    # ── By-symbol breakdown ────────────────────────────────────────────────
    by_sym = s.get("by_symbol", {})
    if by_sym:
        print(f"\n  {B('── 幣種細分 ──────────────────────────────────────')}")
        print(f"  {'幣種':12} {'筆數':>5} {'勝率':>7} {'損益':>10} {'平均獲利':>10} {'平均虧損':>10}")
        print(f"  {'─'*12} {'─'*5} {'─'*7} {'─'*10} {'─'*10} {'─'*10}")
        for sym, d in by_sym.items():
            pnl_s = _fmt_pnl(d["total_pnl"])
            wr_s  = _fmt_wr(d["win_rate"])
            aw_s  = G(f"+${d['avg_win']:,.2f}") if d["avg_win"] > 0 else D("  $0.00")
            al_s  = R(f"-${abs(d['avg_loss']):,.2f}") if d["avg_loss"] < 0 else D("  $0.00")
            print(f"  {sym:12} {d['trades']:>5} {wr_s}  {pnl_s}  {aw_s}  {al_s}")

    # ── Exit breakdown ─────────────────────────────────────────────────────
    reasons = s.get("exit_breakdown", {})
    print(f"\n  {B('── 出場原因分析 ──────────────────────────────────')}")
    print(f"  {_signal_quality(reasons)}")

    # ── Trade list (last 15 if verbose) ───────────────────────────────────
    trades = s.get("trades", [])
    if verbose and trades:
        show = trades[-20:]
        print(f"\n  {B('── 交易明細 (最後20筆) ────────────────────────────')}")
        print(f"  {'#':>4}  {'幣種':10} {'進場':>10} {'出場':>10} {'損益':>10} {'%':>7} {'根數':>5}  原因")
        print(f"  {'─'*4}  {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*7} {'─'*5}  {'─'*12}")
        for i, t in enumerate(show, len(trades) - len(show) + 1):
            sign = "+" if t["net_pnl"] >= 0 else ""
            pnl_s = f"{sign}${t['net_pnl']:,.2f}"
            pct_s = f"{sign}{t['pnl_pct']:.2%}"
            row = (f"  {i:>4}  {t['symbol']:10} ${t['entry_price']:>9,.4f}"
                   f" ${t['exit_price']:>9,.4f} {pnl_s:>10} {pct_s:>7}"
                   f" {t['duration_bars']:>5}  {t['exit_reason']}")
            print(G(row) if t["net_pnl"] > 0 else (R(row) if t["net_pnl"] < 0 else row))

    # ── Strategy diagnosis ─────────────────────────────────────────────────
    notes = _regime_diagnosis(s)
    print(f"\n  {B('── 策略診斷 ──────────────────────────────────────')}")
    for note in notes:
        print(f"  {note}")

    print()
    print(B("═" * 70))


# ── Multi-session compare table ───────────────────────────────────────────────

def print_compare(sessions: List[Dict]):
    if not sessions:
        print("  沒有 session 可比較。")
        return

    print()
    print(B("═" * 90))
    print(B("  📊 SESSION 比較報告"))
    print(B("─" * 90))
    hdr = (f"  {'Session ID':38} {'時框':>4} {'筆數':>5} {'勝率':>7}"
           f" {'總報酬':>8} {'損益':>10} {'回撤':>7} {'Sharpe':>7}")
    print(hdr)
    print(f"  {'─'*38} {'─'*4} {'─'*5} {'─'*7} {'─'*8} {'─'*10} {'─'*7} {'─'*7}")

    for s in sessions:
        sm  = s["summary"]
        cfg = s.get("config", {})
        sid = s["session_id"][:38]
        interval = cfg.get("interval", "?")
        row = (f"  {sid:38} {interval:>4} {sm['total_trades']:>5}"
               f" {_fmt_wr(sm['win_rate'])}"
               f" {_fmt_pct(sm['total_return'])}"
               f" {_fmt_pnl(sm['total_pnl'])}"
               f" {_fmt_dd(sm['max_drawdown'])}"
               f" {_fmt_sharpe(sm['sharpe_ratio'])}")
        print(row)

    print(B("═" * 90))

    # Aggregate summary across all sessions
    all_pnl = sum(s["summary"]["total_pnl"] for s in sessions)
    all_init = sum(s["summary"]["initial_balance"] for s in sessions)
    all_trades = sum(s["summary"]["total_trades"] for s in sessions)
    all_wins = sum(s["summary"]["winning_trades"] for s in sessions)
    print(f"\n  合計 {len(sessions)} sessions：{all_trades} 筆交易，"
          f"勝率 {all_wins/max(all_trades,1):.1%}，"
          f"合計損益 {_fmt_pnl(all_pnl)}")
    print()


# ── Session list ──────────────────────────────────────────────────────────────

def print_list(sessions: List[Dict]):
    if not sessions:
        print(f"\n  {Y('尚無 session 記錄。')}")
        print(f"  執行 paper_trading_run.py （預設啟用 --save）即可建立。\n")
        return

    print()
    print(B(f"  📁 Sessions in {SESSIONS_DIR}  [{len(sessions)} total]"))
    print(B("─" * 70))
    print(f"  {'Session ID':42} {'時框':>4} {'筆數':>5} {'報酬':>9} {'損益':>10}")
    print(f"  {'─'*42} {'─'*4} {'─'*5} {'─'*9} {'─'*10}")
    for s in sessions:
        sm  = s["summary"]
        cfg = s.get("config", {})
        print(f"  {s['session_id']:42} {cfg.get('interval','?'):>4}"
              f" {sm['total_trades']:>5}"
              f" {_fmt_pct(sm['total_return'])}"
              f" {_fmt_pnl(sm['total_pnl'])}")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="session_report",
        description="frost-trader — 歷史 session 執行回報",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list",      action="store_true", help="列出所有 sessions")
    group.add_argument("--all",       action="store_true", help="所有 sessions 完整回報")
    group.add_argument("--today",     action="store_true", help="今日 sessions")
    group.add_argument("--yesterday", action="store_true", help="昨日 sessions")
    group.add_argument("--date",      metavar="YYYY-MM-DD", help="指定日期")
    group.add_argument("--id",        metavar="SESSION_ID", help="單一 session")

    parser.add_argument("--compare", action="store_true",
                        help="輸出多 session 對比表（可與 --yesterday 等組合）")
    parser.add_argument("--no-trades", action="store_true",
                        help="省略交易明細列表")
    args = parser.parse_args()

    all_sessions = _load_all()

    # Determine target sessions
    if args.id:
        target = [s for s in all_sessions if args.id in s["session_id"]]
        if not target:
            print(f"找不到 session: {args.id}")
            sys.exit(1)
    elif args.yesterday:
        target = _filter_by_date(all_sessions, date.today() - timedelta(days=1))
    elif args.today:
        target = _filter_by_date(all_sessions, date.today())
    elif args.date:
        try:
            d = date.fromisoformat(args.date)
        except ValueError:
            print(f"日期格式錯誤: {args.date}（需為 YYYY-MM-DD）")
            sys.exit(1)
        target = _filter_by_date(all_sessions, d)
    elif args.all:
        target = all_sessions
    else:
        # Default: list
        print_list(all_sessions)
        return

    if not target:
        print(f"\n  {Y('指定條件內無 session 記錄。')}\n")
        print_list(all_sessions)
        return

    if args.compare:
        print_compare(target)
    else:
        for s in target:
            print_session(s, verbose=not args.no_trades)
        if len(target) > 1:
            print_compare(target)


if __name__ == "__main__":
    main()
