#!/usr/bin/env python3
"""Persistent live report for batch runs (see batch_run.py).

One report at the repo root accumulates the results of all batch runs:
    <root>/report.json   machine-readable, keyed by job id (app__tag)
    <root>/report.md     rendered Markdown table

A batch run overwrites only the rows of the jobs it ran and stamps them with its timestamp. All other rows
stay, flagged as stale and sorted to the bottom. `batch_run.py --prune` drops the rows of configs that no
longer exist. The logs and elfs of a run are in <root>/batch_run_out/<timestamp>/.

Usage (run from the repo root, or pass the dir holding report.json):
    python3 scripts/batch_run_report.py                 # live-watch the report
    python3 scripts/batch_run_report.py --once          # render once
    python3 scripts/batch_run_report.py --merge batch_run_out/<ts>   # import a run folder
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

# Markers emitted by the simulator (same ones the regression test parses).
RE_ERRORS = re.compile(r"Finished with exit code\s+(\d+)")
# End-of-run summary of the vsim: simulator faults ($error, $fatal, assertions), not the errors that the app counts
RE_VSIM_ERRORS = re.compile(r"Errors:\s+(\d+)")
RE_SIMBACORE = re.compile(r"Simbacore elapsed time:\s+(\d+)\s+cycles")
RE_TOTAL = re.compile(r"Snitch elapsed time:\s+(\d+)\s+cycles")
RE_L1 = re.compile(r"Expected L1 TCDM usage:\s+\d+\s+B\s+\((\d+)\s+KiB\)")
RE_L1_OOM = re.compile(r"L1 TCDM OOM")
# Number of layout errors that memsim's AGU audit located
RE_MODEL_AGU = re.compile(r"AGU layout audit:\s+(\d+)\s+located error")
# Number of stale reads that memsim's safe-to-start check found
RE_MODEL_S2S = re.compile(r"stale_z=(\d+)\s+stale_y=(\d+)")

REPORT_JSON = "report.json"
REPORT_MD = "report.md"

# Pass if errors < ERROR_THRESHOLD
ERROR_THRESHOLD = 5


EMOJI = {
    "PASS": "✅",
    "ERRORS": "❌",
    "OOM": "🔴",
    "RUNNING": "🟢",
    "BUILDING": "🔨",
    "BUILD_FAIL": "🧱",
    "TIMEOUT": "🕒",
    "QUEUED": "🟡",
    "NO_RESULT": "❔",
}

STALE_MARK = "⏰"
CURRENT_MARK = "✨"
CACHED_MARK = "💾"
_WIDE = set(EMOJI.values()) | {"🔴", STALE_MARK, CURRENT_MARK, CACHED_MARK}

# Markdown link [text](url)
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def _dw(s):
    """Display width: an emoji takes two columns, and a markdown link shows only its text."""
    s = _LINK_RE.sub(r"\1", s)
    return len(s) + sum(1 for c in s if c in _WIDE)


def _pad(s, width, right=False):
    fill = " " * max(0, width - _dw(s))
    return fill + s if right else s + fill


def _scan_log(path, regexes):
    """Return the last findall() group of each regex in `path` (None without a match), or None if the file can't be
    opened. Streams line by line, because the log of a runaway sim may not fit in memory."""
    last = [None] * len(regexes)
    try:
        with open(path, errors="replace") as f:
            for line in f:
                for i, rx in enumerate(regexes):
                    m = rx.findall(line)
                    if m:
                        last[i] = m[-1]
    except OSError:
        return None
    return last


def parse_log(path):
    """Return (errors, simbacore, total, l1_bytes, crashed) from a run log, or Nones.

    `errors` is the count of the app's "Finished with exit code N" marker, the only one that the FP8 tolerance applies
    to. `crashed` is set when that marker is missing and the vsim reports a fault."""
    if not path or not os.path.exists(path):
        return None, None, None, None, False
    scanned = _scan_log(path, (RE_ERRORS, RE_SIMBACORE, RE_TOTAL, RE_L1, RE_VSIM_ERRORS))
    if scanned is None:
        return None, None, None, None, False
    comp, sc, tot, l1, vsim = scanned
    if comp is not None:
        errors, crashed = comp, False
    else:
        errors = vsim
        crashed = vsim is not None and int(vsim) > 0
    return errors, sc, tot, l1, crashed


def parse_model_agu_errors(path):
    """Layout errors that the AGU audit located in a .memsim.log, or None if the line is absent."""
    if not path or not os.path.exists(path):
        return None
    scanned = _scan_log(path, (RE_MODEL_AGU,))
    return scanned[0] if scanned else None


def parse_model_s2s_stale(path):
    """Stale reads (z + y) at the app's own start counts in a .memsim.log, or None if the line is absent."""
    if not path or not os.path.exists(path):
        return None
    scanned = _scan_log(path, (RE_MODEL_S2S,))
    if not scanned or scanned[0] is None:
        return None
    z, y = scanned[0]
    return int(z) + int(y)


def parse_build_log_l1(path):
    """Return (l1_kib, oom) of the app's memory model from a build log, where they stand even if an OOM aborted the
    build."""
    if not path or not os.path.exists(path):
        return None, False
    scanned = _scan_log(path, (RE_L1, RE_L1_OOM))
    if scanned is None:
        return None, False
    l1, oom = scanned
    return l1, oom is not None


def _display_status(state, errors, oom=False, crashed=False):
    if state == "queued":
        return "QUEUED"
    if state == "building":
        return "BUILDING"
    if state == "running":
        return "RUNNING"
    if state == "build_failed":
        return "BUILD_FAIL"
    if state == "timeout":
        return "TIMEOUT"
    if state == "done":
        if crashed:
            return "ERRORS"
        if errors is None:
            return "NO_RESULT"
        if errors.isdigit() and int(errors) < ERROR_THRESHOLD:
            return "PASS"
        # Nonzero error count: an OOM-predicted run gets the clearer OOM label;
        # otherwise ERRORS (a small count may be quantization noise, not a true fail).
        return "OOM" if oom else "ERRORS"
    return state.upper()


def _read_json(path):
    for _ in range(5):  # tolerate a concurrent atomic rewrite
        try:
            with open(path) as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            time.sleep(0.05)
    return None


def _write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def merge_run_into_report(report_dir, rundir):
    """Merge the current results of the batch run in `rundir` into the report in `report_dir`."""
    stamp = os.path.basename(os.path.normpath(rundir))
    status = _read_json(os.path.join(rundir, "status.json"))
    if status is None:
        return
    commit = status.get("commit")

    report_path = os.path.join(report_dir, REPORT_JSON)
    report = _read_json(report_path) or {"jobs": {}}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    cur = status.get("jobs", {})
    report.setdefault("jobs", {})

    for jid, job in cur.items():
        cached = job.get("cached", False)
        prev = report["jobs"].get(jid, {})  # existing row (carries the reused result)
        if cached:
            # Keep the stored vsim columns and refresh the Model columns if memsim ran
            row = {
                **prev,
                # The labels are not part of the job id and may have changed
                "name": job.get("name"),
                "model": job.get("model"),
                "batch_run": stamp,
                "cached": True,
                "state": prev.get("state", job.get("state", "done")),
                "updated": now,
            }
            memsim_log = os.path.join(rundir, os.path.splitext(job["log"])[0] + ".memsim.log")
            if os.path.exists(memsim_log):
                m_errors, m_sc, m_tot, _, _ = parse_log(memsim_log)
                # A memsim run without a result does not blank the row
                if m_sc is not None:
                    agu = parse_model_agu_errors(memsim_log)
                    stale = parse_model_s2s_stale(memsim_log)
                    if agu is not None or stale is not None:
                        m_errors = str(int(agu or 0) + int(stale or 0))
                    row.update(model_errors=m_errors, model_simbacore=m_sc, model_total=m_tot)
                    plot_abs = os.path.join(rundir, os.path.splitext(job["log"])[0] + ".timeline.png")
                    if os.path.exists(plot_abs):
                        row["timeline"] = os.path.relpath(plot_abs, report_dir)
            report["jobs"][jid] = row
            continue
        log_abs = os.path.join(rundir, job["log"])
        errors, sc, tot, sim_l1, crashed = parse_log(log_abs)
        # memsim writes its own log, with the same markers
        memsim_log = os.path.join(rundir, os.path.splitext(job["log"])[0] + ".memsim.log")
        m_errors, m_sc, m_tot, _, _ = parse_log(memsim_log)
        # Model Err: the errors that the AGU audit and the safe-to-start check located, or else the exit code
        agu = parse_model_agu_errors(memsim_log)
        stale = parse_model_s2s_stale(memsim_log)
        if agu is not None or stale is not None:
            m_errors = str(int(agu or 0) + int(stale or 0))
        # The memory model prints the L1 peak and the OOM flag during the build. Apps without one print it in the sim.
        build_log = os.path.join(rundir, os.path.splitext(job["log"])[0] + ".build.log")
        l1, oom = parse_build_log_l1(build_log)
        if l1 is None:
            l1 = sim_l1
        # Timeline plot of memsim
        plot_abs = os.path.join(rundir, os.path.splitext(job["log"])[0] + ".timeline.png")
        log_rel = os.path.relpath(log_abs, report_dir)
        report["jobs"][jid] = {
            "app": job["app"],
            "tag": job.get("tag", ""),
            "name": job.get("name"),
            "model": job.get("model"),
            "params": job.get("params", {}),
            "seqLen": job.get("seqLen"),
            "dModel": job.get("dModel"),
            "n_tiles": job.get("n_tiles"),
            "batch_run": stamp,
            "commit": commit,
            "log": log_rel,
            "timeline": os.path.relpath(plot_abs, report_dir) if os.path.exists(plot_abs) else None,
            "state": job.get("state", "?"),
            "cached": cached,
            "errors": errors,
            "crashed": crashed,
            "simbacore": sc,
            "total": tot,
            "model_errors": m_errors,
            "model_simbacore": m_sc,
            "model_total": m_tot,
            "l1_kib": l1,
            "l1_oom": oom,
            "updated": now,
        }
    report["updated"] = now
    _write_json_atomic(report_path, report)
    # Render the human-readable markdown copy alongside it.
    with open(os.path.join(report_dir, REPORT_MD), "w") as f:
        f.write(render_report(report_dir))


# These get their own columns; don't repeat them in the keyword Params column.
SPECIAL_KEYS = {"seqLen", "dim0", "dModel", "dim1", "nb_tiles", "n_tiles"}


def _fmt_other(params):
    """Render every param that doesn't get its own column, as `k=v`."""
    items = [(k, v) for k, v in (params or {}).items() if k not in SPECIAL_KEYS]
    if not items:
        return "—"
    return ", ".join(f"{k.replace('safe_to_start_', 's2s_')}={v}" for k, v in items)


def _fmt_col(v):
    return "—" if v in (None, "") else str(v)


def _fmt_num(s):
    return f"{int(s):,}" if s and s.isdigit() else (s or "—")


def _fmt_l1(s, oom=False):
    """L1 TCDM peak (KiB, as the app printed it) -> a `<KiB> KiB` cell, or em-dash.
    Appends an OOM marker when the predicted peak exceeds the TCDM budget."""
    if not (s and str(s).isdigit()):
        return "—"
    return f"{int(s):,} KiB" + (" 🔴OOM" if oom else "")


def _log_link(report_dir, log_rel):
    """Link to the sim log of a job, or to its build log if it never ran, relative to report_dir."""
    if not log_rel:
        return "—"
    build_rel = os.path.splitext(log_rel)[0] + ".build.log"
    if os.path.exists(os.path.join(report_dir, log_rel)):
        return f"[log]({log_rel})"
    if os.path.exists(os.path.join(report_dir, build_rel)):
        return f"[build]({build_rel})"
    return "—"


def _plot_link(report_dir, plot_rel):
    """Link to the timeline plot of a job, or em-dash if absent, relative to report_dir."""
    if plot_rel and os.path.exists(os.path.join(report_dir, plot_rel)):
        return f"[plot]({plot_rel})"
    return "—"


def _md_table(headers, aligns, rows):
    """Markdown table, cells padded so the raw source also aligns in a terminal."""
    widths = [max(_dw(h), *(_dw(r[i]) for r in rows)) if rows else _dw(h) for i, h in enumerate(headers)]
    rights = [a == "right" for a in aligns]
    out = ["| " + " | ".join(_pad(h, widths[i], rights[i]) for i, h in enumerate(headers)) + " |"]
    seps = []
    for i, w in enumerate(widths):
        seps.append(("-" * (w + 1) + ":") if rights[i] else (":" + "-" * (w + 1)))
    out.append("|" + "|".join(seps) + "|")
    for r in rows:
        out.append("| " + " | ".join(_pad(c, widths[i], rights[i]) for i, c in enumerate(r)) + " |")
    return "\n".join(out)


def current_commit(report_dir):
    """Short HEAD of the repo the report lives in, to flag rows built off old commits."""
    try:
        out = subprocess.check_output(["git", "-C", report_dir, "rev-parse", "--short", "HEAD"])
        return out.decode().strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def render_report(report_dir):
    """Render the accumulated report as Markdown from report_dir/report.json."""
    report = _read_json(os.path.join(report_dir, REPORT_JSON))
    if report is None or not report.get("jobs"):
        return f"_No batch-run report yet in {report_dir}._\n"

    head = current_commit(report_dir)
    jobs = report["jobs"]
    # The current run or, when viewing standalone, the last one. PASS is marked differently in older rows.
    stamps = [e.get("batch_run") for e in jobs.values() if e.get("batch_run")]
    latest_run = max(stamps) if stamps else None
    counts = {}
    rows = []
    for e in jobs.values():
        disp = _display_status(e.get("state", "?"), e.get("errors"), e.get("l1_oom"), e.get("crashed"))
        counts[disp] = counts.get(disp, 0) + 1
        status = f"{EMOJI.get(disp, '')} {disp}".strip()
        commit = e.get("commit")
        # Flag rows whose run predates the current HEAD -- their numbers may be stale.
        if not commit:
            commit_cell = "—"
        elif head and commit != head:
            commit_cell = f"{commit} ⚠️"
        else:
            commit_cell = commit
        # Stale = not from the most recent batch run: marked with an icon and sorted to the bottom
        stale = bool(latest_run) and e.get("batch_run") != latest_run
        if stale:
            batch_cell = STALE_MARK
        elif e.get("cached"):
            batch_cell = CACHED_MARK
        else:
            batch_cell = CURRENT_MARK
        row = (
            _fmt_col(e.get("name")),
            _fmt_col(e.get("model")),
            e["app"],
            _fmt_col(e.get("seqLen")),
            _fmt_col(e.get("dModel")),
            _fmt_col(e.get("n_tiles")),
            _fmt_other(e.get("params")),
            batch_cell,
            commit_cell,
            status,
            e.get("errors") or "—",
            _fmt_num(e.get("simbacore")),
            _fmt_num(e.get("total")),
            e.get("model_errors") or "—",
            _fmt_num(e.get("model_simbacore")),
            _fmt_num(e.get("model_total")),
            _fmt_l1(e.get("l1_kib"), e.get("l1_oom")),
            _log_link(report_dir, e.get("log")),
            _plot_link(report_dir, e.get("timeline")),
        )
        rows.append((stale, row))
    # Fresh rows first, then by user-defined name and app name
    rows.sort(key=lambda sr: (sr[0], sr[1][0], sr[1][2]))
    rows = [r for _, r in rows]

    tally = " · ".join(f"{EMOJI.get(k, '')} {v} {k}" for k, v in sorted(counts.items()))
    headers = [
        "Name",
        "Model",
        "App",
        "seqLen",
        "dModel",
        "n_tiles",
        "Params",
        "Run",
        "Commit",
        "Status",
        "Errors",
        "SimbaCore",
        "Total",
        "Model Err",
        "Model SimbaCore",
        "Model Total",
        "L1 TCDM",
        "Log",
        "Plot",
    ]
    aligns = [
        "left",
        "left",
        "left",
        "right",
        "right",
        "right",
        "left",
        "left",
        "left",
        "left",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "left",
        "left",
    ]
    head_note = f" · HEAD `{head}`" if head else ""
    return (
        "# SNAX batch-run report\n\n"
        f"_Updated {report.get('updated', '?')} · {len(jobs)} jobs{head_note} · {tally}_\n\n"
        + _md_table(headers, aligns, rows)
        + "\n"
    )


def watch(report_dir, interval):
    while True:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(render_report(report_dir))
        sys.stdout.flush()
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser(description="Persistent batch-run report")
    ap.add_argument(
        "report_dir", nargs="?", default=".", help="directory holding report.json (default: cwd / repo root)"
    )
    ap.add_argument("--interval", type=float, default=3.0, help="refresh seconds (default 3)")
    ap.add_argument("--once", action="store_true", help="render once and exit")
    ap.add_argument("--merge", metavar="RUNDIR", help="merge a specific batch-run folder into the report, then render")
    args = ap.parse_args()

    if args.merge:
        merge_run_into_report(args.report_dir, args.merge)
        sys.stdout.write(render_report(args.report_dir))
    elif args.once:
        sys.stdout.write(render_report(args.report_dir))
    else:
        watch(args.report_dir, args.interval)


if __name__ == "__main__":
    main()
