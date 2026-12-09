import argparse
from pathlib import Path
import sys
import time

import pytest

from engine_rtx_adam2502 import INPUTS, plan_updates, supervise, utc_timestamp


def test_deadline_and_equal_budgets():
    assert utc_timestamp("2026-12-10T09:00:00+03:00") == utc_timestamp("2026-12-10T06:00:00+00:00")
    with pytest.raises(argparse.ArgumentTypeError, match="timezone offset"):
        utc_timestamp("2026-12-10T09:00:00")
    assert plan_updates(0, 3600, 600, [4000, 3000], 5000) == int(1200 * .85 * 3000 / INPUTS)
    assert plan_updates(0, 3600, 600, [4000, 3000], 4) == 4
    assert plan_updates(0, 600, 400, [4000, 3000], 4) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-group watchdog")
def test_deadline_stops_term_ignoring_descendant(tmp_path):
    pid_file = tmp_path / "pid"
    code = """
import os
from pathlib import Path
import signal
import sys
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if os.fork() == 0:
    Path(sys.argv[1]).write_text(str(os.getpid()))
while True:
    time.sleep(.1)
"""
    end = time.time() + 16
    assert supervise([sys.executable, "-c", code, str(pid_file)], end) == 124
    assert time.time() < end
    proc = Path("/proc") / pid_file.read_text() / "stat"
    for _ in range(20):
        if not proc.exists() or proc.read_text().split(") ", 1)[1][0] == "Z":
            break
        time.sleep(.05)
    else:
        pytest.fail("Grandchild remained alive past watchdog kill")

def test_adam_reset_changes_state_only_and_resume_restores_it():
    import torch
    from engine_torch176 import continuation_adam

    saved_model = torch.nn.Linear(2, 1)
    original = torch.optim.AdamW(saved_model.parameters(), lr=1e-6)
    saved_model(torch.ones(1, 2)).sum().backward()
    original.step()
    source = original.state_dict()
    reset_model = torch.nn.Linear(2, 1)
    reset_model.load_state_dict(saved_model.state_dict())
    reset = continuation_adam(reset_model, None, reset=True, verify=True)
    kept = continuation_adam(saved_model, source, verify=True)
    assert not reset.state
    for a, b in zip(saved_model.parameters(), reset_model.parameters()):
        assert torch.equal(a, b)
        assert kept.state[a]["step"].item() == 1
        assert torch.equal(kept.state[a]["exp_avg"], original.state[a]["exp_avg"])
    assert kept.param_groups[0]["betas"] == reset.param_groups[0]["betas"] == (.9, .95)
    assert kept.param_groups[0]["weight_decay"] == reset.param_groups[0]["weight_decay"] == 0
    restored = continuation_adam(reset_model, kept.state_dict(), verify=True)
    assert all(state["step"].item() == 1 for state in restored.state.values())
    with pytest.raises(ValueError, match="Adam moment"):
        continuation_adam(reset_model, dict(source, state={}), verify=True)

@pytest.mark.parametrize("fail_upload", [False, True])
def test_campaign_rejects_bad_probe_and_keeps_only_unpublished_state(tmp_path, monkeypatch, fail_upload):
    import json
    from types import SimpleNamespace
    import huggingface_hub
    import engine_rtx_adam2502 as run
    from extent import status_autostart, weekend_storage_176 as store

    # Restore the host environment after campaign's staging variables.
    monkeypatch.setattr(run.os, "environ", run.os.environ.copy())
    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setattr(run, "message", lambda text: None)
    monkeypatch.setattr(status_autostart, "ensure_listener", lambda *args: None)
    root = tmp_path / "ram"
    root.mkdir()
    def workspace(work):
        run.write_json(work / "ram-workspace.json", {"path": str(root)})
        return root

    monkeypatch.setattr(store, "create_ram_workspace", workspace)
    monkeypatch.setattr(store, "verify_owned", lambda candidate: candidate)
    monkeypatch.setattr(store, "disk_guard", lambda *args: None)
    monkeypatch.setattr(run, "REFERENCE", tmp_path / "reference.json")
    run.write_json(run.REFERENCE, {"corpus_identity": "fixture"})
    for name in ("source", "config"):
        d = root / name
        d.mkdir()
        (d / ("CURRENT.pt" if name == "source" else "config.json")).write_text(name)
    source = root / "source" / "CURRENT.pt"
    monkeypatch.setattr(run, "SHA", run.digest_file(source))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kw: root / "config/config.json")
    monkeypatch.setattr(run, "PackedCorpus", lambda path: SimpleNamespace(
        identity="fixture", arrays=dict(train=range(run.CURSOR + 4 * INPUTS), validation=range(131072))))
    updates = {}

    class Child:
        def __init__(self, command, **kwargs):
            spec = json.loads(command[-1])
            branch, path = Path(spec["root"]), Path(spec["result"])
            mode = spec["mode"]
            self.returncode = 0
            if mode == "probe":
                batch = spec["options"]["batch"]
                if batch == 16:
                    self.returncode = 1
                    run.write_json(path, dict(status="failed", error_type="OutOfMemoryError"))
                else:
                    run.write_json(path, dict(status="measured", finite=True,
                                              input_tokens_per_second=4000 - abs(batch - 8)))
            elif mode == "train":
                actual = spec["comparison"]["target_step"]
                assert spec["options"]["batch"] == 8
                updates[branch.name] = actual
                checkpoint = branch / "CURRENT.pt"
                checkpoint.write_text(branch.name)
                run.write_json(branch / "CURRENT.json", dict(sha256=run.digest_file(checkpoint), step=actual))
                run.write_json(path, dict(status="matched_complete", local_checkpoint_step=actual,
                                          branches={branch.name.upper(): dict(step=actual)}))
            elif branch.name == "reset" and fail_upload:
                self.returncode = 1
            else:
                descriptor = run.read(branch / "CURRENT.json")
                run.write_json(branch / "published.json", dict(descriptor, commit="verified", file="fixture"))

        def poll(self):
            return self.returncode

    monkeypatch.setattr(run.subprocess, "Popen", Child)
    work = tmp_path / "work"
    args = run.cli().parse_args(["--until", "2099-12-10T09:00:00+03:00",
                                "--work-dir", str(work), "--corpus", "edu", "--c4", "c4"])
    if fail_upload:
        with pytest.raises(SystemExit) as failure:
            run.campaign(args)
        assert failure.value.code == 1
        assert (root / "reset/CURRENT.pt").exists()
        assert not (root / "saved/CURRENT.pt").exists()
    else:
        run.campaign(args)
        assert not root.exists()
    assert updates == dict(saved=run.STEP + 4, reset=run.STEP + 4)
    report = run.read(work / "summary.json")
    assert report["status"] == ("failed" if fail_upload else "matched_complete")
