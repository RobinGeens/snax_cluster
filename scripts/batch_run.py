#!/usr/bin/env python3
"""Run a whole batch of simulations from one config file.

Reads an hjson config listing apps and, per app, a list of param-override sets. Each
(app, override-set) is a job: the app's .elf is built in the podman container and then
simulated on the vsim and on the memsim model. The tracked params_in.hjson is never
modified, a build reads a generated params file instead (PARAMS_IN).

Hardware: the jobs only rebuild their app; run scripts/build_sim.sh before a batch
run so the RTL, runtime libs and vsim are current. The datagen cache is dropped
whenever the chisel-ssm revision changes.

Scheduling:
  * Datagen lane: one serial worker for the jobs whose golden data is not cached yet,
    because sbt is memory-heavy and cannot run two at a time.
  * Fast-build pool: `build_parallel` workers for the jobs whose data is cached, which
    only compile.
  * Builds of the same app are serialized, because they share its build and
    generated/data directories.
  * Sims run concurrently, bounded by `max_parallel` (the OOM knob). Builds do not wait
    for them.

Robustness:
  * One batch run at a time (flock). regression_test.sh builds in its own clone and has
    its own lock.
  * Every child runs in its own recorded process group. A watchdog reaps them if the
    orchestrator dies uncleanly, and the next run sweeps what is left.
  * Per-sim ulimits (vsim_vmem_gb, vsim_fsize_gb) contain runaway sims.

The results go into the persistent report of batch_run_report.py.

Usage (run from anywhere in the repo):
    python3 scripts/batch_run.py                       # uses <root>/batch_run_config.hjson
    python3 scripts/batch_run.py path/to/other.hjson
"""
import argparse
import fcntl
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

import hjson

import batch_run_report

# Process trees are only ever killed while they still contain one of these tools
# (guards every sweep against PID reuse).
_SWEEP_MARKS = ("vsim", "snitch_cluster", "memsim", "podman", "timeout", "plot_timeline")

# Standalone reaper, started by _start_watchdog. It blocks on a pipe from the orchestrator. When the pipe closes,
# however the orchestrator ended, it kills the recorded process groups and the build containers of this run.
_WATCHDOG_SRC = r"""
import os, signal, subprocess, sys, time

pgid_file, prefix = sys.argv[1], sys.argv[2]
sys.stdin.buffer.read()  # blocks until the parent is gone, however it died

MARKS = ("vsim", "snitch_cluster", "memsim", "podman", "timeout", "plot_timeline")

def group_cmdlines(pg):
    cmds = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % d) as f:
                rest = f.read().rsplit(")", 1)[1].split()
            if int(rest[2]) != pg:
                continue
            with open("/proc/%s/cmdline" % d, "rb") as f:
                cmds.append(f.read().replace(b"\0", b" ").decode("utf-8", "replace"))
        except (OSError, IndexError, ValueError):
            continue
    return cmds

try:
    with open(pgid_file) as f:
        pgids = sorted({int(x) for x in f.read().split()})
except (OSError, ValueError):
    pgids = []

for sig in (signal.SIGTERM, signal.SIGKILL):
    for pg in pgids:
        if pg > 1 and any(m in c for c in group_cmdlines(pg) for m in MARKS):
            print("sweeping leftover process group %d (sig %d)" % (pg, sig), flush=True)
            try:
                os.killpg(pg, sig)
            except OSError:
                pass
    if sig == signal.SIGTERM:
        time.sleep(5)

try:
    out = subprocess.run(
        ["podman", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=60
    ).stdout
except Exception:
    out = ""
for name in out.split():
    if name.startswith(prefix):
        print("removing leftover build container %s" % name, flush=True)
        subprocess.run(["podman", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("watchdog done", flush=True)
"""

CONTAINER = "ghcr.io/kuleuven-micas/snax:main"
VSIM_BIN = "bin/snitch_cluster.vsim"
# Host-side memory simulator, run per job next to the vsim. Its results fill the Model columns of the report.
MEMSIM_BIN = "bin/snitch_cluster.memsim"
# chisel-ssm revision the datagen cache was filled with
DATAGEN_CACHE_REV = ".datagen_cache/.chisel_ssm_rev"


def repo_root():
    out = subprocess.check_output(["git", "rev-parse", "--show-toplevel"])
    return out.decode().strip()


def git_commit(root):
    """Short HEAD hash of the repo a run is built from, for staleness tracking."""
    try:
        out = subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"])
        return out.decode().strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def slug(value):
    return str(value).replace("/", "-").replace(" ", "")


def make_tag(overrides):
    if not overrides:
        return "default"
    return "_".join(f"{k}{slug(v)}" for k, v in sorted(overrides.items()))


def _pick(d, *keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


class BatchRun:
    def __init__(self, config_path=None, no_redo=False, skip_lock=False):
        self.cli_no_redo = no_redo
        self.root = repo_root()
        # mount chisel-ssm
        out = subprocess.check_output(["bender", "path", "chisel-ssm"], cwd=self.root, stderr=subprocess.DEVNULL)
        self.chisel = os.path.normpath(out.decode().strip())
        self.cluster = os.path.join(self.root, "target", "snitch_cluster")
        # One batch run at a time, because they share the build dirs, the datagen cache and report.json. The OS releases
        # the lock when the process dies. --remodel and --prune skip it.
        self._lock_fd = None
        if not skip_lock:
            self._lock_fd = open(os.path.join(self.root, ".batch_run.lock"), "w")
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                held = open(os.path.join(self.root, ".batch_run.lock")).read().strip()
                sys.exit(
                    f"Another batch run is already active ({held or '?'}). "
                    f"Refusing to start a second one -- concurrent batch runs corrupt shared "
                    f"state. Lock: {self.root}/.batch_run.lock"
                )
            self._lock_fd.seek(0)
            self._lock_fd.truncate()
            self._lock_fd.write(str(os.getpid()))
            self._lock_fd.flush()

        if config_path is None:
            config_path = os.path.join(self.root, "batch_run_config.hjson")
        self.config_path = os.path.abspath(config_path)
        with open(self.config_path) as f:
            self.cfg = hjson.load(f)

        self.max_parallel = int(self.cfg.get("max_parallel", 2))
        # Concurrent compiles with cached data, the datagen lane comes on top
        self.build_parallel = int(self.cfg.get("build_parallel", 4))
        # Per-run wall-clock cap in seconds; 0 disables (default: none).
        self.timeout = int(self.cfg.get("timeout", 0))
        # Build (podman make) wall-clock cap; 0 disables
        self.build_timeout = int(self.cfg.get("build_timeout", 0))
        # Caps per sim on address space and file size (.dasm traces) [GiB], 0 disables them
        self.vsim_vmem_gb = int(self.cfg.get("vsim_vmem_gb", 48))
        self.vsim_fsize_gb = int(self.cfg.get("vsim_fsize_gb", 32))
        # Default of `force`, which a param set can override. With `force: false` a job with a stored result is not
        # built or simulated on the vsim again, see _mark_cached.
        self.force = bool(self.cfg.get("force", True))
        self.cached_jobs = []

        # Args outside the datagen cache key: the filter-out patterns of CACHE_ARGS in common-datagen.mk
        with open(os.path.join(self.cluster, "sw", "apps", "common-datagen.mk")) as f:
            patterns = re.search(r"^CACHE_ARGS\s*:=\s*\$\(filter-out ([^,]+),", f.read(), re.M).group(1)
        self.cache_key_drop = tuple(p.rstrip("%") for p in patterns.split())

        # The report lives at the repo root, the logs and elfs of each run in their own timestamped dir
        self.report_dir = self.root
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.rundir = os.path.join(self.root, "batch_run_out", ts)
        os.makedirs(self.rundir, exist_ok=True)
        # Process groups of all children, for the watchdog and the sweep of the next run
        self.pgids_path = os.path.join(self.rundir, ".pgids")

        self.sim_sem = threading.Semaphore(self.max_parallel)
        self.status_lock = threading.Lock()
        self.sim_threads = []
        self.sim_threads_lock = threading.Lock()

        # Running children, to kill their process groups on cancel
        self.procs = {}  # pid -> Popen
        self.procs_lock = threading.Lock()
        self.aborted = threading.Event()
        # Names of the live build containers, see _podman_rm. Guarded by procs_lock.
        self.build_containers = set()
        self._build_seq = 0
        # One build lock per app. _app_locks_guard guards their creation.
        self._app_locks = defaultdict(threading.Lock)
        self._app_locks_guard = threading.Lock()

        self.jobs = self._build_job_list()  # ordered list per lane
        self._mark_cached()  # tag the jobs that reuse their stored vsim result
        self.status = {
            "rundir": self.rundir,
            "config_path": self.config_path,
            "started": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "max_parallel": self.max_parallel,
            "commit": git_commit(self.root),
            "complete": False,
            "jobs": {},
        }
        for lane in self.jobs:
            for job in lane:
                self.status["jobs"][job["id"]] = {
                    "app": job["app"],
                    "tag": job["tag"],
                    "name": job["name"],
                    "model": job["model"],
                    "overrides": dict(job["overrides"]),
                    "params": job["all_params"],
                    "seqLen": job["seqLen"],
                    "dModel": job["dModel"],
                    "n_tiles": job["n_tiles"],
                    "log": job["id"] + ".log",
                    # Cached jobs start as `done`, so that they never show as queued
                    "cached": job["cached"],
                    "state": "done" if job["cached"] else "queued",
                    "rc": None,
                }
        self._write_status()

    def _build_job_list(self):
        """Return a list of lanes; each lane is an ordered list of job dicts."""
        lanes = []
        seen_ids = set()
        missing_errors = []  # strict-validation failures, reported all at once
        for entry in self.cfg["runs"]:
            app = entry["app"]
            # Every key of the app's params_in.hjson must also be given by each param set, so that no stale default is
            # inherited silently
            base = {}
            bpath = self.params_path(app)
            if os.path.exists(bpath):
                with open(bpath) as f:
                    base = hjson.load(f)
            param_sets = entry.get("params") or [{}]
            lane = []
            for overrides in param_sets:
                overrides = dict(overrides)
                # Not workload params: `force` (None inherits the global one) and the labels for the Name and Model
                # columns of the report
                force = overrides.pop("force", None)
                name = overrides.pop("name", None)
                model = overrides.pop("model", None)
                missing = [k for k in base if k not in overrides]
                if missing:
                    missing_errors.append(
                        f"  {app}: param-set {dict(overrides) or '{}'} is missing "
                        f"{missing} (present in {app}/data/params_in.hjson)"
                    )
                eff = {**base, **overrides}
                tag = make_tag(overrides)
                jid = f"{app}__{tag}"
                n = 2
                while jid in seen_ids:  # disambiguate duplicate override sets
                    jid = f"{app}__{tag}__{n}"
                    n += 1
                seen_ids.add(jid)
                lane.append(
                    {
                        "id": jid,
                        "app": app,
                        "tag": tag,
                        "name": name,
                        "model": model,
                        "force": force,
                        "overrides": overrides,
                        "all_params": dict(eff),
                        "seqLen": _pick(eff, "seqLen", "dim0"),
                        "dModel": _pick(eff, "dModel", "dim1"),
                        "n_tiles": _pick(eff, "nb_tiles", "n_tiles"),
                    }
                )
            lanes.append(lane)
        if missing_errors:
            sys.exit(
                "Config error: every param-set must specify all params present in "
                "the app's params_in.hjson (no silent inheritance).\n" + "\n".join(missing_errors)
            )
        return lanes

    def _job_force(self, job):
        """Effective force for one job: --no-redo on the CLI forces it off for every
        job; otherwise the param-set's own `force` if it set one, else the global
        config `force`."""
        if self.cli_no_redo:
            return False
        return self.force if job["force"] is None else bool(job["force"])

    def _mark_cached(self):
        """Set job["cached"] for the jobs that reuse their stored vsim result.

        A job is cached if its effective force is false and its last run in report.json completed: state `done`, an
        error count, cycle counts and no crash. A cached job is not built, and only memsim runs again."""
        report = {}
        report_path = os.path.join(self.report_dir, "report.json")
        if os.path.exists(report_path):
            try:
                with open(report_path) as f:
                    report = json.load(f).get("jobs", {})
            except (OSError, json.JSONDecodeError):
                report = {}

        kept, cached = [], []
        for lane in self.jobs:
            for job in lane:
                prev = report.get(job["id"], {})
                # A crashed run can reach `done` with an error line too, but it has no cycle counts
                has_cycles = (prev.get("simbacore") not in (None, "", "None")) or (
                    prev.get("total") not in (None, "", "None")
                )
                produced_result = (
                    prev.get("state") == "done"
                    and prev.get("errors") is not None
                    and not prev.get("crashed")
                    and has_cycles
                )
                job["cached"] = (not self._job_force(job)) and produced_result
                (cached if job["cached"] else kept).append(job["id"])
        self.cached_jobs = cached
        # For the end-of-run summary, because the live view clears the screen
        self.no_redo_summary = (kept, cached)

    # --- status helpers ---
    def _write_status(self):
        tmp = os.path.join(self.rundir, "status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.status, f, indent=2)
        os.replace(tmp, os.path.join(self.rundir, "status.json"))

    def set_state(self, jid, state, rc=None):
        with self.status_lock:
            self.status["jobs"][jid]["state"] = state
            if rc is not None:
                self.status["jobs"][jid]["rc"] = rc
            self._write_status()

    # --- paths ---
    def params_path(self, app):
        return os.path.join(self.cluster, "sw", "apps", app, "data", "params_in.hjson")

    def built_elf(self, app):
        return os.path.join(self.cluster, "sw", "apps", app, "build", app + ".elf")

    # --- build / run primitives ---
    def write_temp_params(self, job):
        """Write the job's full params to a temp file in the rundir and return its path, or None for an app without
        params. The rundir lies in the repo, which the container sees at the same path."""
        if not os.path.exists(self.params_path(job["app"])):
            if job["overrides"]:
                raise FileNotFoundError(
                    f"{job['app']} has no params_in.hjson but overrides were " f"given: {job['overrides']}"
                )
            return None  # params-less app (e.g. nop) with empty overrides
        path = os.path.join(self.rundir, job["id"] + ".params.hjson")
        with open(path, "w") as f:
            hjson.dump(job["all_params"], f)
        return path

    # --- child process management ---
    def _spawn(self, cmd, stdout):
        p = subprocess.Popen(cmd, cwd=self.cluster, stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
        with self.procs_lock:
            self.procs[p.pid] = p
        # start_new_session makes the child the leader of its own process group
        try:
            with open(self.pgids_path, "a") as f:
                f.write(f"{p.pid}\n")
        except OSError:
            pass
        return p

    def _capped(self, cmd):
        """Wrap a host-side sim command with soft ulimits (address space, max file
        size) so one runaway process cannot take the server down or fill the volume."""
        limits = []
        if self.vsim_vmem_gb > 0:
            limits.append(f"ulimit -S -v {self.vsim_vmem_gb * 1024 * 1024}")
        if self.vsim_fsize_gb > 0:
            limits.append(f"ulimit -S -f {self.vsim_fsize_gb * 2 * 1024 * 1024}")
        if not limits:
            return cmd
        return ["bash", "-c", "; ".join(limits) + '; exec "$@"', "--", *cmd]

    def _reap(self, p):
        with self.procs_lock:
            self.procs.pop(p.pid, None)

    @staticmethod
    def _killpg(p, sig):
        try:
            os.killpg(os.getpgid(p.pid), sig)
        except (ProcessLookupError, PermissionError):
            pass

    @staticmethod
    def _podman_rm(name):
        """Force-remove a build container by name. The container outlives its `podman run` client, so killing the
        client's process group does not stop the build."""
        try:
            subprocess.run(
                ["podman", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def terminate_all(self):
        """Kill every tracked child's process group (SIGTERM, then SIGKILL)."""
        self.aborted.set()
        with self.procs_lock:
            procs = list(self.procs.values())
        for p in procs:
            self._killpg(p, signal.SIGTERM)
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._killpg(p, signal.SIGKILL)
        with self.procs_lock:
            names = list(self.build_containers)
        for name in names:
            self._podman_rm(name)

    def _cache_args(self, job):
        """The job's CACHE_ARGS of common-datagen.mk. Only picks the lane, the build checks the cache itself."""
        args = (f"{k}={v}" for k, v in job["all_params"].items())
        return " ".join(a for a in args if not a.startswith(self.cache_key_drop))

    def _datagen_ready(self, job):
        """Whether the job's golden data is in the datagen cache, so that its `make` runs no sbt."""
        if not os.path.exists(self.params_path(job["app"])):
            return True  # params-less app (e.g. nop): no datagen at all
        cargs = self._cache_args(job)
        cache_dir = os.path.join(self.cluster, ".datagen_cache", job["app"])
        # The makefile hashes the args with a trailing newline and stores them without
        key = hashlib.md5((cargs + "\n").encode()).hexdigest()
        tar = os.path.join(cache_dir, key + ".tar")
        args_file = os.path.join(cache_dir, key + ".args")
        if not os.path.exists(tar):
            return False
        try:
            with open(args_file) as f:
                return f.read() == cargs
        except OSError:
            return False

    def _app_lock(self, app):
        with self._app_locks_guard:
            return self._app_locks[app]

    def build(self, app, params_path, blog):
        env_args = ["-e", f"PARAMS_IN={params_path}"] if params_path else []
        # Clean first: on NFS, make may take the new params file as older than data.h and keep the data of another job.
        # The container gets a name for _podman_rm.
        with self.procs_lock:
            self._build_seq += 1
            name = f"batchbuild_{os.getpid()}_{self._build_seq}"
            self.build_containers.add(name)
        cmd = [
            "podman",
            "run",
            "--rm",
            "-i",
            "--name",
            name,
            *env_args,
            "-v",
            f"{self.root}:{self.root}",
            "-v",
            f"{self.chisel}:{self.chisel}",
            "-w",
            self.cluster,
            CONTAINER,
            "bash",
            "-c",
            f"make -C sw/apps/{app} clean && make -C sw/apps/{app}",
        ]
        with open(blog, "wb") as f:
            p = self._spawn(cmd, f)
            try:
                return p.wait(timeout=(self.build_timeout or None))
            except subprocess.TimeoutExpired:
                f.write(b"\n[batch_run] BUILD TIMEOUT\n")
                f.flush()
                self._podman_rm(name)  # stop the container, not just the client
                self._killpg(p, signal.SIGTERM)
                p.wait()
                return 124
            finally:
                self._reap(p)
                # --rm only covers a clean exit
                self._podman_rm(name)
                with self.procs_lock:
                    self.build_containers.discard(name)

    def run_memsim(self, jid, elf):
        """Run memsim on the staged .elf into `<jid>.memsim.log` and plot its timeline. The result only fills the Model
        columns of the report, the job state follows the vsim. Skipped if the memsim binary was never built."""
        if not os.path.exists(os.path.join(self.cluster, MEMSIM_BIN)):
            return
        log = os.path.join(self.rundir, jid + ".memsim.log")
        csv = os.path.join(self.rundir, jid + ".timeline.csv")
        with open(log, "w") as f:
            p = self._spawn(self._capped([MEMSIM_BIN, elf, "--timeline", csv]), f)
            try:
                p.wait(timeout=(self.timeout or None))
            except subprocess.TimeoutExpired:
                self._killpg(p, signal.SIGTERM)
                p.wait()
                f.write("\n[batch_run] MEMSIM TIMEOUT\n")
            finally:
                self._reap(p)
        self.make_timeline_plot(jid, csv)

    def make_timeline_plot(self, jid, csv):
        """Render the timeline CSV to `<jid>.timeline.png` via sim/plot_timeline.py. A failure does not affect the
        job."""
        plotter = os.path.join(self.cluster, "sim", "plot_timeline.py")
        if not os.path.exists(csv) or not os.path.exists(plotter):
            return
        png = os.path.splitext(csv)[0] + ".png"  # <jid>.timeline.png
        # App and overrides for the title of the plot
        info = self.status["jobs"].get(jid, {})
        cmd = [sys.executable, plotter, "--csv", csv, "-o", png]
        if info.get("app"):
            cmd += ["--name", info["app"]]
        overrides = info.get("overrides") or {}
        if overrides:
            cmd += ["--params", "   ".join(f"{k}={v}" for k, v in sorted(overrides.items()))]
        with open(os.path.join(self.rundir, jid + ".plot.log"), "w") as f:
            p = self._spawn(cmd, f)
            try:
                p.wait(timeout=(self.timeout or 120))
            except subprocess.TimeoutExpired:
                self._killpg(p, signal.SIGTERM)
                p.wait()
            finally:
                self._reap(p)

    def run_sim(self, jid, elf):
        """Run memsim, then the vsim when a simulation slot is free, and delete the staged .elf."""
        log = os.path.join(self.rundir, jid + ".log")
        try:
            if not self.aborted.is_set():
                self.run_memsim(jid, elf)
            with self.sim_sem:
                if self.aborted.is_set():
                    return
                self.set_state(jid, "running")
                with open(log, "w") as f:
                    p = self._spawn(self._capped([VSIM_BIN, elf]), f)
                    try:
                        rc = p.wait(timeout=(self.timeout or None))
                    except subprocess.TimeoutExpired:
                        self._killpg(p, signal.SIGTERM)
                        p.wait()
                        f.write("\n[batch_run] TIMEOUT\n")
                        self.set_state(jid, "timeout")
                        return
                    finally:
                        self._reap(p)
                if not self.aborted.is_set():
                    self.set_state(jid, "done", rc=rc)
        finally:
            try:
                os.remove(elf)
            except OSError:
                pass

    def _build_order(self):
        """Round-robin across apps: appA[0], appB[0], ..., appA[1], appB[1], ...

        The first run of every app thus builds, and starts to simulate, as early as possible."""
        order = []
        for i in range(max((len(lane) for lane in self.jobs), default=0)):
            for lane in self.jobs:
                if i < len(lane):
                    order.append(lane[i])
        return order

    def _process_job(self, job):
        """Build one job, stage its elf and dispatch its sim. A cached job only runs memsim on its stored elf."""
        if self.aborted.is_set():
            return
        jid, app = job["id"], job["app"]
        elf_cache = os.path.join(os.path.dirname(self.rundir), ".elf_cache")
        if job["cached"]:
            # Runs in every batch, so that the Model columns follow the current memsim. --remodel fills the elf cache.
            cached_elf = os.path.join(elf_cache, jid + ".elf")
            if os.path.exists(cached_elf):
                self.run_memsim(jid, cached_elf)
            return
        self.set_state(jid, "building")
        params_path = self.write_temp_params(job)
        staged = os.path.join(self.rundir, jid + ".elf")
        with self._app_lock(app):
            if self.aborted.is_set():
                return
            rc = self.build(app, params_path, os.path.join(self.rundir, jid + ".build.log"))
            # Stage the elf before another build of this app can overwrite it
            if rc == 0:
                shutil.copy2(self.built_elf(app), staged)
        if rc != 0:
            # On abort the build was killed: leave it queued, not build_failed.
            self.set_state(jid, "queued" if self.aborted.is_set() else "build_failed", rc=rc)
            return
        # Keep the elf for later batches in which the job is cached
        os.makedirs(elf_cache, exist_ok=True)
        shutil.copy2(staged, os.path.join(elf_cache, jid + ".elf"))
        # Dispatch the sim asynchronously and move on to the next build.
        t = threading.Thread(target=self.run_sim, args=(jid, staged), daemon=True)
        with self.sim_threads_lock:
            self.sim_threads.append(t)
        t.start()

    def build_worker(self):
        """Build all jobs in the two lanes of the module docstring. Returns once every build is done and has dispatched
        its sim."""
        cached, ready, needs = [], [], []
        for job in self._order:
            if job["cached"]:
                cached.append(job)
            elif self._datagen_ready(job):
                ready.append(job)
            else:
                needs.append(job)

        # Fast pool: the cached jobs, which only run memsim, and the compiles with cached data
        pool_q = queue.Queue()
        for job in cached + ready:
            pool_q.put(job)

        def pool_worker():
            while not self.aborted.is_set():
                try:
                    job = pool_q.get_nowait()
                except queue.Empty:
                    return
                self._process_job(job)

        def datagen_worker():
            # Serial: at most one sbt runs at a time across the whole batch.
            for job in needs:
                if self.aborted.is_set():
                    return
                self._process_job(job)

        workers = [threading.Thread(target=pool_worker, daemon=True) for _ in range(max(1, self.build_parallel))]
        workers.append(threading.Thread(target=datagen_worker, daemon=True))
        for w in workers:
            w.start()
        for w in workers:
            w.join()

    @staticmethod
    def _group_cmdlines(pg):
        """Command lines of every process in process group `pg`."""
        cmds = []
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    rest = f.read().rsplit(")", 1)[1].split()
                if int(rest[2]) != pg:
                    continue
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    cmds.append(f.read().replace(b"\0", b" ").decode("utf-8", "replace"))
            except (OSError, IndexError, ValueError):
                continue
        return cmds

    def _sweep_stale(self):
        """Kill the leftovers of runs that died without cleanup: recorded process groups that still contain our tools,
        and build containers whose owner is dead. A running regression test keeps its containers."""
        out_root = os.path.dirname(self.rundir)
        swept = 0
        for d in sorted(os.listdir(out_root)):
            rundir = os.path.join(out_root, d)
            pf = os.path.join(rundir, ".pgids")
            if os.path.abspath(rundir) == os.path.abspath(self.rundir) or not os.path.isfile(pf):
                continue
            try:
                with open(pf) as f:
                    pgids = sorted({int(x) for x in f.read().split()})
            except (OSError, ValueError):
                pgids = []
            live = [
                pg for pg in pgids if pg > 1 and any(m in c for c in self._group_cmdlines(pg) for m in _SWEEP_MARKS)
            ]
            for sig in (signal.SIGTERM, signal.SIGKILL):
                for pg in live:
                    try:
                        os.killpg(pg, sig)
                    except OSError:
                        pass
                if live and sig == signal.SIGTERM:
                    time.sleep(3)
            swept += len(live)
            try:
                os.remove(pf)  # swept; never signal these (possibly reused) pgids again
            except OSError:
                pass
        try:
            out = subprocess.run(
                ["podman", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=60
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        for name in out.split():
            m = re.match(r"(?:batchbuild|rtbuild|buildsim)_(\d+)_", name)
            if m and not os.path.exists(f"/proc/{m.group(1)}"):
                self._podman_rm(name)
                swept += 1
        if swept:
            print(f"[batch_run] swept {swept} stale process group(s)/container(s) left by dead runs")

    def _start_watchdog(self):
        """Start the _WATCHDOG_SRC reaper on a pipe held by this process."""
        self._watchdog = subprocess.Popen(
            [sys.executable, "-c", _WATCHDOG_SRC, self.pgids_path, f"batchbuild_{os.getpid()}_"],
            stdin=subprocess.PIPE,
            stdout=open(os.path.join(self.rundir, "watchdog.log"), "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def _ensure_datagen_cache_rev(self):
        """Drop the datagen cache if it was filled by another chisel-ssm revision: its key
        is the data shape only, so stale golden data/mode words would otherwise hit."""
        rev = subprocess.check_output(["git", "-C", self.chisel, "rev-parse", "HEAD"]).decode().strip()
        marker = os.path.join(self.cluster, DATAGEN_CACHE_REV)
        try:
            with open(marker) as f:
                if f.read() == rev:
                    return
        except OSError:
            pass
        cache = os.path.dirname(marker)
        print(f"[batch_run] datagen cache not from chisel-ssm {rev[:8]}: clearing {cache}")
        shutil.rmtree(cache, ignore_errors=True)
        os.makedirs(cache)
        with open(marker, "w") as f:
            f.write(rev)

    # --- driver ---
    def run(self):
        # Cancelling the orchestrator (Ctrl-C, kill, or tmux kill-pane/SIGHUP)
        # tears down every build/vsim process group.
        def on_signal(signum, _frame):
            raise KeyboardInterrupt

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, on_signal)

        self._sweep_stale()
        self._start_watchdog()
        self._ensure_datagen_cache_rev()
        self._order = self._build_order()
        builder = threading.Thread(target=self.build_worker, daemon=True)
        builder.start()

        interrupted = False
        try:
            # Main thread owns the terminal: render live until everything done.
            while True:
                self._render()
                with self.sim_threads_lock:
                    sims = list(self.sim_threads)
                sims_done = all(not t.is_alive() for t in sims)
                if not builder.is_alive() and sims_done:
                    break
                time.sleep(2)
        except KeyboardInterrupt:
            interrupted = True
            print("\nCancelled -- terminating all build/vsim processes...")
        finally:
            self.terminate_all()

        with self.status_lock:
            self.status["complete"] = True
            self._write_status()
        self._render()
        if interrupted:
            print("\nBatch run cancelled. All child processes terminated.")
            print(f"  Logs:   {self.rundir}")
            print(f"  Report: {os.path.join(self.report_dir, 'report.md')}")
            return
        print("\nBatch run complete.")
        print(f"  Logs:   {self.rundir}")
        print(f"  Report: {os.path.join(self.report_dir, 'report.md')}")
        kept, cached = self.no_redo_summary
        if cached:
            print(
                f"  force:false: ran {len(kept)} job(s); skipped the build and vsim of {len(cached)} cached "
                f"job(s) (kept the stored vsim result, memsim only)."
            )
            for jid in cached:
                print(f"    skipped {jid}")

    def _render(self):
        # Merge this batch run's current results into the single persistent report,
        # then mirror it to the terminal.
        batch_run_report.merge_run_into_report(self.report_dir, self.rundir)
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(batch_run_report.render_report(self.report_dir))
        sys.stdout.flush()

    def _probe_elf_config(self, elf):
        """Read the (seqLen, dModel) an elf was built for from memsim's --acc line."""
        try:
            env = {**os.environ, "MEMSIM_ACC": "1"}
            out = subprocess.run(
                [MEMSIM_BIN, elf], cwd=self.cluster, env=env, capture_output=True, text=True, timeout=60
            ).stderr
        except Exception:
            return None
        m = re.search(r"seqLen=(\d+) dModel=(\d+)", out)
        return (m.group(1), m.group(2)) if m else None

    def remodel(self):
        """--remodel: run only memsim, on every cached or built elf, and refresh the Model columns of the report. Seeds
        .elf_cache from each app's build/<app>.elf, matched to a job by the config in the elf."""
        elf_cache = os.path.join(os.path.dirname(self.rundir), ".elf_cache")
        os.makedirs(elf_cache, exist_ok=True)
        jobs = [j for lane in self.jobs for j in lane]
        # Mark every job cached, so that the merge keeps the stored vsim columns
        for j in jobs:
            self.status["jobs"][j["id"]]["cached"] = True
            self.status["jobs"][j["id"]]["state"] = self.status["jobs"][j["id"]].get("state", "done")
        by_app = {}
        for j in jobs:
            by_app.setdefault(j["app"], []).append(j)
        # Seed: probe each app's build elf once; cache it under the matching job's id.
        for app, applist in by_app.items():
            be = self.built_elf(app)
            if not os.path.exists(be):
                continue
            cfg = self._probe_elf_config(be)
            if not cfg:
                continue
            # Only seed if a single job matches, otherwise the elf may belong to another one
            matches = [j for j in applist if (str(j.get("seqLen")), str(j.get("dModel"))) == cfg]
            if len(matches) != 1:
                continue
            dst = os.path.join(elf_cache, matches[0]["id"] + ".elf")
            if not os.path.exists(dst):
                shutil.copy2(be, dst)
        # Run memsim on every job that now has a cached elf
        n = 0
        for j in jobs:
            jid = j["id"]
            ce = os.path.join(elf_cache, jid + ".elf")
            if not os.path.exists(ce):
                continue
            self.status["jobs"][jid]["cached"] = True
            self.status["jobs"][jid]["state"] = self.status["jobs"][jid].get("state", "done")
            self.run_memsim(jid, ce)
            n += 1
        self._write_status()
        self._render()
        print(f"\n--remodel: re-ran memsim on {n} cached elf(s); report Model columns refreshed (vsim reused).")
        print(f"  Report: {os.path.join(self.report_dir, 'report.md')}")

    def prune(self):
        """--prune: drop the report.json rows whose job is no longer in the config. Backs up report.json first."""
        cur_ids = {j["id"] for lane in self.jobs for j in lane}
        report_path = os.path.join(self.report_dir, batch_run_report.REPORT_JSON)
        rep = batch_run_report._read_json(report_path) or {"jobs": {}}
        jobs = rep.get("jobs", {})
        orphans = [jid for jid in jobs if jid not in cur_ids]
        if not orphans:
            print("--prune: no orphaned rows; nothing to do.")
            return
        shutil.copy2(report_path, report_path + ".bak")
        for jid in orphans:
            del jobs[jid]
        batch_run_report._write_json_atomic(report_path, rep)
        with open(os.path.join(self.report_dir, batch_run_report.REPORT_MD), "w") as f:
            f.write(batch_run_report.render_report(self.report_dir))
        print(f"--prune: removed {len(orphans)} orphaned row(s); kept {len(jobs)}. Backup: {report_path}.bak")


def main():
    ap = argparse.ArgumentParser(description="Run a batch of simulations")
    ap.add_argument(
        "config", nargs="?", default=None, help="batch-run config (.hjson); default: <repo-root>/batch_run_config.hjson"
    )
    ap.add_argument(
        "--no-redo",
        action="store_true",
        help="force every job to force:false: skip the build and vsim of configs that already produced a "
        "result (PASS or errors) and only run memsim on their stored elf; the report keeps their last "
        "vsim result. New configs and ones whose last run was build_fail/timeout/no_result still "
        "run. Overrides per-config `force`.",
    )
    ap.add_argument(
        "--remodel",
        action="store_true",
        help="re-run ONLY the fast memsim model on every cached/buildable elf and refresh the report's "
        "Model columns (reusing the stored vsim). No build, no vsim. Seeds .elf_cache from the apps' "
        "current build/ elfs. Use after changing the memsim binary to refresh numbers in seconds.",
    )
    ap.add_argument(
        "--prune",
        action="store_true",
        help="drop report.json rows whose config is no longer in the batch config (dead 'orphan' rows "
        "left over from renamed params), then re-render. Backs up report.json first. No build/vsim/memsim.",
    )
    args = ap.parse_args()
    br = BatchRun(args.config, no_redo=args.no_redo, skip_lock=args.remodel or args.prune)
    if args.prune:
        br.prune()
    elif args.remodel:
        br.remodel()
    else:
        br.run()


if __name__ == "__main__":
    main()
