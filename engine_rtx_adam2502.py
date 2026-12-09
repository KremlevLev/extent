"""RTX paired full-CE continuation from EXP176 step2502, saved versus reset Adam."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from engine_torch176 import CONTEXT, EFFECTIVE, INPUTS, REFERENCE, worker
from extent.broad_corpus import PackedCorpus, digest_file, write_json

ARMS = ("saved", "reset")
STEP, CURSOR = 2502, 124_878_848
SHA = "d62339838b407ffbc332e4d96df699aa7810a980110df3b84631359945acc71b"
REVISION = "51622cd35a33f79cf283c0d21dc9be961d38d8de"
SOURCE = "experiments/exp176-paired-precision-v1/fp32/CURRENT.pt"
PREFIX = "experiments/rtx-adam2502-v1"
REPORT = "rtx-adam2502-status.json"
EXPERIMENT = "RTX-Adam2502"


def utc_timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("Specify the deadline with a timezone offset")
    return parsed.timestamp()


def plan_updates(now, end, reserve, rates, available):
    per_arm = (end - now) / len(ARMS) - reserve
    return min(available, math.floor(max(0, per_arm) * .85 * min(rates) / INPUTS))


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def kill_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def supervise(command, until):
    """Use one POSIX process group for training and all compiler/transport children."""
    if time.time() >= until - 15:
        raise ValueError("Deadline has already passed or is too close")
    child = subprocess.Popen(command, start_new_session=True)
    interrupted = False

    def stop(_signal, _frame):
        nonlocal interrupted
        interrupted = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while child.poll() is None and not interrupted and time.time() < until - 12:
            time.sleep(.2)
        timed_out = child.poll() is None
        if timed_out:
            kill_group(child.pid, signal.SIGTERM)
            stop_at = min(until - 2, time.time() + 8)
            while child.poll() is None and time.time() < stop_at:
                time.sleep(.1)
        kill_group(child.pid, signal.SIGKILL)
        child.wait()
        return (130 if interrupted else 124) if timed_out else child.returncode
    finally:
        kill_group(child.pid, signal.SIGKILL)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--until", type=utc_timestamp, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--c4", type=Path, required=True)
    p.add_argument("--save-reserve-minutes", type=float, default=27)
    p.add_argument("--memory-gib", type=float, default=88)
    p.add_argument("--min-free-gib", type=float, default=30)
    p.add_argument("--gpu", default="0")
    p.add_argument("--clear-stop", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    return p


def message(text):
    from extent.notifications import send_telegram_message
    try:
        send_telegram_message("Extent RTX Adam2502: " + text, timeout=5)
    except Exception as exc:
        print("Telegram:", type(exc).__name__, flush=True)


def execute_child():
    from extent.hf_download_retry import DownloadPolicy
    from engine_torch170 import sync_remote

    spec = json.loads(sys.argv[2])
    root = Path(spec["root"])
    result = Path(spec["result"])
    if spec["mode"] == "upload":
        local = read(root / "CURRENT.json")
        if not local or local["sha256"] != digest_file(root / "CURRENT.pt"):
            raise ValueError("Local CURRENT checksum differs")
        policy = DownloadPolicy(root.parent / "transport", deadline=spec["deadline"] - 10)
        remote = sync_remote(root, result, policy, prefix=spec["prefix"], remove_local=False,
                             checkpoint_step=local["step"])
        if remote["sha256"] != local["sha256"]:
            raise ValueError("Published CURRENT checksum differs")
        write_json(root / "published.json", remote)
        return
    opts = argparse.Namespace(**spec["options"])
    try:
        worker(opts, root, Path(spec["work"]), comparison=spec["comparison"])
    except Exception as exc:
        data = read(result)
        data.update(status="failed", error_type=type(exc).__name__)
        write_json(result, data)
        raise


def campaign(args):
    from filelock import FileLock
    from extent.hf_download_retry import DownloadPolicy
    from extent.quality_172 import SOURCE as QWEN, SOURCE_REVISION
    from extent.status_autostart import ensure_listener
    from extent.weekend_storage_176 import create_ram_workspace, disk_guard, verify_owned

    work = args.work_dir.resolve()
    reserve = args.save_reserve_minutes * 60
    hard = args.until - 15
    if not all(map(math.isfinite, (reserve, args.memory_gib, args.min_free_gib))):
        raise ValueError("Resource limits must be finite")
    if reserve < 18 * 60 or args.memory_gib < 40 or args.min_free_gib < 25:
        raise ValueError("Need at least 18 minutes per save, 40 GiB GPU and 25 GiB free SSD")
    if hard - time.time() < 2 * reserve + 900:
        raise ValueError("Insufficient time for two arms and both saves")
    if not os.environ.get("HF_TOKEN"):
        raise ValueError("HF_TOKEN is required")
    work.mkdir(parents=True, exist_ok=True)
    paths = {arm: work / (arm + ".json") for arm in ARMS}
    code = {name: digest_file(Path(__file__).parent / name) for name in (
        "engine_rtx_adam2502.py", "engine_torch176.py", "extent/torch_continue_176.py",
        "extent/torch_clean_170.py")}
    status = dict(contract=dict(experiment=EXPERIMENT), deadline_unix=args.until)
    remote_prefix = PREFIX + "/" + hashlib.sha256(str(work).encode()).hexdigest()[:20]

    def stopped(name="STOP"):
        return (work / name).exists()

    def refresh(phase, **fields):
        arms = {arm: read(path) for arm, path in paths.items()}
        branches = {key: value for report in arms.values() for key, value in report.get("branches", {}).items()}
        pending = [arm for arm, row in arms.items()
                   if row.get("local_checkpoint_step") is not None and
                   row.get("remote", {}).get("step") != row["local_checkpoint_step"]]
        status.update(status=phase, branches=branches, pending_slots=pending, **fields)
        write_json(work / REPORT, status)

    def launch(spec, log, limit, probe=False):
        command = [sys.executable, "-u", "-m", "engine_rtx_adam2502", "_child", json.dumps(spec)]
        with log.open("a", encoding="utf-8") as stream:
            child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            while child.poll() is None and time.time() < limit and not (probe and (stopped() or stopped("FAST_STOP"))):
                refresh("preflight" if probe else ("saving" if spec["mode"] == "upload" else "running"))
                time.sleep(min(2, max(0, limit - time.time())))
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=min(3, max(0, hard - time.time())))
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                return 124
            return child.returncode

    with FileLock(str(work / "server.lock"), timeout=0):
        old = read(work / "plan.json")
        for flag in ("STOP", "FAST_STOP"):
            if args.clear_stop:
                (work / flag).unlink(missing_ok=True)
            elif stopped(flag):
                raise ValueError(flag + " exists. Use --clear-stop to resume.")
        refresh("preparing")
        try:
            if not os.environ.get("TELEGRAM_CHAT_ID") and os.environ.get("TELEGRAM_USER_ID"):
                os.environ["TELEGRAM_CHAT_ID"] = os.environ["TELEGRAM_USER_ID"]
            ensure_listener(work, REPORT)
        except Exception as exc:
            print("Status listener:", type(exc).__name__, flush=True)
        message("started; saved vs reset Adam; CE")
        try:
            disk_guard(work, args.min_free_gib)
            root = create_ram_workspace(work)
            for name in ("tmp", "inductor", "triton", "hf-cache"):
                (root / name).mkdir(exist_ok=True)
            os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, TMPDIR=str(root / "tmp"),
                              TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
                              TRITON_CACHE_DIR=str(root / "triton"), HF_HOME=str(root / "hf-cache"),
                              HF_HUB_DISABLE_XET="1", USE_TORCH="1", USE_TF="0", USE_FLAX="0")
            from huggingface_hub import hf_hub_download

            repo = os.environ.get("EXTENT_HF_CHECKPOINT_REPO", "levkremlev888/extent")
            policy = DownloadPolicy(root / "transport", deadline=hard - 2 * reserve)
            corpus, c4 = PackedCorpus(args.corpus), PackedCorpus(args.c4)
            expected = read(REFERENCE)
            if corpus.identity != expected["corpus_identity"]:
                raise ValueError("FineWeb-Edu corpus does not match the pinned training stream")
            if min(len(corpus.arrays["validation"]), len(c4.arrays["validation"])) < 128 * CONTEXT:
                raise ValueError("Both validation streams require 128 windows")
            available = (len(corpus.arrays["train"]) - CURSOR) // INPUTS
            if available < 3:
                raise ValueError("Training stream has insufficient fresh tokens")
            source = root / "source" / "CURRENT.pt"
            source.parent.mkdir(exist_ok=True)
            if not source.exists():
                downloaded = policy.call(hf_hub_download, repo_id="levkremlev888/extent",
                    repo_type="dataset", filename=SOURCE, revision=REVISION, local_dir=str(source.parent))
                Path(downloaded).replace(source)
            if digest_file(source) != SHA:
                source.unlink()
                raise ValueError("Pinned EXP176 state checksum differs")
            config = Path(policy.call(hf_hub_download, repo_id=QWEN, filename="config.json",
                revision=SOURCE_REVISION, local_dir=str(root / "config"))).parent
            controls = dict(experiment=EXPERIMENT, source_sha=SHA, source_revision=REVISION,
                source_step=STEP, source_cursor=CURSOR, sequence_length=CONTEXT, effective_batch=EFFECTIVE,
                lr=1e-6, objective="CE", corpus_identity=corpus.identity, c4_identity=c4.identity, code=code)

            def spec(arm, mode, batch, backend, limit, updates, result):
                branch = root / arm
                branch.mkdir(exist_ok=True)
                contract = dict(controls, arm=arm, batch=batch, backend=backend, target_updates=updates)
                comparison = dict(source=str(source), config=str(config), source_step=STEP,
                    source_cursor=CURSOR, source_nll=2.537057278677821, arm=arm,
                    target_step=STEP + updates, contract=contract, corpus=str(args.corpus.resolve()),
                    c4=str(args.c4.resolve()))
                options = dict(result=str(result), stage=mode, batch=batch, backend=backend, deadline=limit,
                    save_reserve_minutes=0, memory_gib=args.memory_gib, min_free_gib=args.min_free_gib)
                return dict(root=str(branch), work=str(work), result=str(result), mode=mode,
                    options=options, comparison=comparison)

            if old and old["controls"] != controls:
                raise ValueError("Stored comparison contract differs. Use a new work directory.")
            if not old or args.preflight_only:
                rates = {}
                probe_end = min(hard - 2 * reserve - 600, time.time() + 35 * 60)
                candidates = (("chunked-compiled", (8, 4, 12, 16, 2, 1)), ("chunked", (8, 4, 2, 1)))
                for backend, batches in candidates:
                    for batch in batches:
                        pair = []
                        for arm in ARMS:
                            if time.time() >= probe_end or stopped() or stopped("FAST_STOP"):
                                break
                            tag = f"probe-{backend}-{batch}-{arm}"
                            result = work / (tag + ".json")
                            result.unlink(missing_ok=True)
                            limit = min(probe_end, time.time() + 7 * 60)
                            rc = launch(spec(arm, "probe", batch, backend, limit, 3, result),
                                        work / (tag + ".log"), limit, probe=True)
                            row = read(result)
                            if rc != 0 or row.get("status") != "measured" or not row.get("finite"):
                                print("Probe rejected", tag, rc, row.get("error_type"), flush=True)
                                break
                            pair.append(row["input_tokens_per_second"])
                        if len(pair) == len(ARMS):
                            rates[backend, batch] = pair
                if stopped() or stopped("FAST_STOP"):
                    refresh("stopped_before_training")
                    message("stopped during preflight")
                    return
                if not rates:
                    raise RuntimeError("No verified common CUDA backend/batch. See probe logs.")
                backend, batch = max(rates, key=lambda key: min(rates[key]))
                measured = rates[backend, batch]
                updates = plan_updates(time.time(), hard, reserve, measured, available)
                if updates < 1:
                    raise RuntimeError("No matched training budget remains")
                current = dict(controls=controls, batch=batch, backend=backend, target_updates=updates,
                    rates=dict(zip(ARMS, measured)), available_updates=available, remote_prefix=remote_prefix)
                write_json(work / "preflight.json", current)
                print("Matched preflight:", backend, "batch", batch, "tok/s", measured,
                      "target inputs/arm", updates * INPUTS, flush=True)
                if args.preflight_only:
                    refresh("preflight_complete")
                    message("preflight complete; measured " + str([round(x) for x in measured]))
                    return
                old = current
                write_json(work / "plan.json", old)

            batch, backend, updates = (old[k] for k in ("batch", "backend", "target_updates"))
            if not 0 < updates <= available:
                raise ValueError("Plan exceeds available fresh corpus")
            failures = []
            for index, arm in enumerate(ARMS):
                if stopped() or stopped("FAST_STOP"):
                    break
                end = time.time() + (hard - time.time()) / (len(ARMS) - index)
                train_end = end - reserve
                result = paths[arm]
                previous = read(result)
                if previous.get("status") == "matched_complete" and previous.get("remote", {}).get("step") == STEP + updates:
                    continue
                settings = spec(arm, "train", batch, backend, train_end - 120, updates, result)
                branch = Path(settings["root"])
                local = read(branch / "CURRENT.json")
                remote = previous.get("remote", {})
                if local and (branch / "CURRENT.pt").exists():
                    if local["sha256"] != digest_file(branch / "CURRENT.pt"):
                        raise ValueError("Local recovery checksum differs")
                elif (branch / "CURRENT.pt").exists():
                    raise ValueError("Local recovery descriptor missing")
                elif remote:
                    downloaded = policy.call(hf_hub_download, repo_id=repo, repo_type="dataset",
                        filename=remote["file"], revision=remote["commit"], local_dir=str(branch))
                    if digest_file(Path(downloaded)) != remote["sha256"]:
                        raise ValueError("Remote recovery checksum differs")
                    Path(downloaded).replace(branch / "CURRENT.pt")
                    write_json(branch / "CURRENT.json", dict(sha256=remote["sha256"], step=remote["step"]))
                elif previous.get("local_checkpoint_step"):
                    raise ValueError("Checkpoint is missing locally and was never verified remotely")
                if time.time() >= train_end - 120:
                    break
                rc = launch(settings, work / (arm + ".log"), train_end)
                row = read(result)
                if rc:
                    failures.append(arm)
                if not (branch / "CURRENT.pt").exists() or stopped("FAST_STOP"):
                    if stopped("FAST_STOP"):
                        break
                    continue
                published = branch / "published.json"
                published.unlink(missing_ok=True)
                upload = dict(mode="upload", root=str(branch), result=str(result), deadline=end,
                              prefix=remote_prefix + "/" + arm)
                if launch(upload, work / (arm + "-upload.log"), end - 5) != 0:
                    failures.append(arm + "-upload")
                    continue
                remote = read(published)
                if remote["sha256"] != read(branch / "CURRENT.json")["sha256"]:
                    raise ValueError("Remote verification record differs")
                row["remote"] = remote
                row["local_checkpoint_step"] = remote["step"]
                row["branches"][arm.upper()]["durable_step"] = remote["step"]
                write_json(result, row)
                # With the remote pointer recorded, this arm's RAM snapshot can be removed.
                (branch / "CURRENT.pt").unlink()
                (branch / "CURRENT.json").unlink()

            reports = {arm: read(path) for arm, path in paths.items()}
            complete = all(row.get("status") == "matched_complete" and
                           row.get("remote", {}).get("step") == STEP + updates for row in reports.values())
            phase = "matched_complete" if complete else (
                "fast_paused" if stopped("FAST_STOP") else "failed" if failures else "partial")
            write_json(work / "summary.json", dict(status=phase, reports=reports, failures=failures, plan=old))
            if not any((root / arm / "CURRENT.pt").exists() for arm in ARMS):
                owned = verify_owned(root)
                if not any(path.is_symlink() for path in owned.rglob("*")):
                    shutil.rmtree(owned)
                    (work / "ram-workspace.json").unlink()
            refresh(phase, failures=failures)
            message(f"{phase}; target {updates * INPUTS:,} tokens/arm; summary.json")
            if failures:
                raise SystemExit(1)
        except Exception as exc:
            refresh("failed", error_type=type(exc).__name__)
            message("failed; recovery retained; " + type(exc).__name__)
            raise


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        execute_child()
        return
    internal = len(sys.argv) > 1 and sys.argv[1] == "_campaign"
    args = cli().parse_args(sys.argv[2:] if internal else None)
    if internal:
        campaign(args)
        return
    if sys.platform != "linux":
        raise SystemExit("Run this RTX campaign on Linux")
    rc = supervise([sys.executable, "-u", "-m", "engine_rtx_adam2502", "_campaign", *sys.argv[1:]], args.until)
    if rc == 124:
        from filelock import FileLock, Timeout
        try:
            with FileLock(str(args.work_dir / "server.lock"), timeout=0):
                path = args.work_dir / REPORT
                data = read(path)
                data.update(status="hard_deadline", deadline_unix=args.until)
                write_json(path, data)
        except (OSError, Timeout):
            pass
        message("hard deadline reached; local recovery retained")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
