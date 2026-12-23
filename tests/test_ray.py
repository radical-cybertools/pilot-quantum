import csv
import json
import os
from unittest.mock import MagicMock, patch

import pytest
import ray

from conftest import LocalPilotCompute
from pilot.pilot_enums_exceptions import ExecutionEngine
from pilot.plugins.ray_v2.cluster import RayManager


# --------------------------------------------------------------------------- unit


def test_stop_ray_success(workdir):
    mgr = RayManager(workdir)
    with patch("subprocess.Popen") as popen:
        popen.return_value.communicate.return_value = (b"", b"")
        popen.return_value.returncode = 0
        mgr.stop_ray()
        popen.assert_called_once()
        assert popen.call_args.args[0] == ["ray", "stop"]


def test_stop_ray_failure_raises(workdir):
    mgr = RayManager(workdir)
    with patch("subprocess.Popen") as popen:
        popen.return_value.communicate.return_value = (b"", b"boom")
        popen.return_value.returncode = 1
        with pytest.raises(RuntimeError, match="boom"):
            mgr.stop_ray()


def test_start_scheduler_writes_info_file(workdir):
    mgr = RayManager(workdir)
    ip = "10.0.0.5"
    head = MagicMock()
    head.poll.return_value = 0
    with patch.object(mgr, "stop_ray"), \
         patch.object(mgr, "_stop_existing_processes"), \
         patch("pilot.plugins.ray_v2.cluster.get_localhost", return_value=ip), \
         patch("subprocess.Popen", return_value=head) as popen, \
         patch("pilot.plugins.ray_v2.cluster.ray.init") as init:
        # Ray returns its own string object; equality, not identity, must match.
        init.return_value.address_info = {"node_ip_address": "".join(["10.0.0.", "5"])}
        mgr.start_scheduler()

    cmd = popen.call_args.args[0]
    assert cmd[:3] == ["ray", "start", "--head"]
    assert f"--node-ip-address={ip}" in cmd
    with open(mgr.scheduler_info_file) as f:
        info = json.load(f)
    assert info == {
        "agent_scheduler_address": f"{ip}:6379",
        "master_url": f"ray://{ip}:10001",
        "web_ui_url": f"http://{ip}:8265",
    }
    with patch.object(mgr, "is_scheduler_started", return_value=True):
        assert mgr.get_config_data() == info


def test_worker_config_and_agent_args(workdir):
    mgr = RayManager(workdir)
    mgr._setup_pilot_job({
        "name": "p1",
        "cores_per_node": 4,
        "gpus_per_node": 2,
        "cuda_visible_devices": "0,1",
        "ray_override_resources": {"qpu": 1},
    })
    with open(mgr.worker_config_file) as f:
        cfg = json.load(f)
    assert cfg["cores_per_node"] == "4"
    assert cfg["gpus_per_node"] == "2"
    assert cfg["cuda_visible_devices"] == "0,1"
    assert "qpu" in cfg["ray_override_resources"]

    args = mgr._get_saga_job_arguments()
    assert args[:2] == ["-m", "pilot.plugins.ray_v2.agent"]
    assert args[args.index("-n") + 1] == "p1"


# ------------------------------------------------------------------ integration


@pytest.fixture(scope="module")
def ray_local():
    here = os.path.dirname(os.path.abspath(__file__))
    pythonpath = os.pathsep.join([os.path.dirname(here), here])
    ctx = ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False,
                   ignore_reinit_error=True,
                   runtime_env={"env_vars": {"PYTHONPATH": pythonpath}})
    yield ctx
    ray.shutdown()


def square(x):
    return x * x


def fail():
    raise ValueError("expected failure")


def test_ray_submit_wait_get(ray_local, workdir):
    mgr = RayManager(workdir)
    pcs = LocalPilotCompute(ExecutionEngine.RAY, workdir, ray_local, mgr)

    tasks = [pcs.submit_task(square, i, task_name=f"t{i}") for i in range(5)]
    assert all(isinstance(t, ray.ObjectRef) for t in tasks)

    pcs.wait_tasks(tasks)
    assert pcs.get_results(tasks) == [i * i for i in range(5)]


def test_ray_resources_option(ray_local, workdir):
    pcs = LocalPilotCompute(ExecutionEngine.RAY, workdir, ray_local, RayManager(workdir))
    ref = pcs.submit_task(square, 7, resources={"num_cpus": 1})
    assert ray.get(ref) == 49


def test_ray_failure_recorded_in_metrics(ray_local, workdir):
    pcs = LocalPilotCompute(ExecutionEngine.RAY, workdir, ray_local, RayManager(workdir))
    ok = pcs.submit_task(square, 3, task_name="ok")
    bad = pcs.submit_task(fail, task_name="bad")
    assert pcs.get_results([ok, bad]) == [9, None]

    with open(os.path.join(workdir, "metrics.csv")) as f:
        rows = {r["task_id"]: r for r in csv.DictReader(f)}
    assert rows["ok"]["status"] == "SUCCESS"
    assert rows["bad"]["status"] == "FAILED"
    assert "expected failure" in rows["bad"]["error_msg"]
