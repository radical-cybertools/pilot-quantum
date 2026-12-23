import csv
import json
import os
import shlex
from unittest.mock import MagicMock, patch

import distributed
import pytest
from distributed import Client, Future, LocalCluster

from conftest import LocalPilotCompute
from pilot.pilot_enums_exceptions import ExecutionEngine
from pilot.plugins.dask_v2.agent import DaskPilotAgent
from pilot.plugins.dask_v2.cluster import DaskManager


# --------------------------------------------------------------------------- unit


def test_start_scheduler_parses_address(workdir):
    mgr = DaskManager(workdir)
    log_file = os.path.join(workdir, "dask_scheduler.log")

    def fake_popen(cmd, stdout, stderr):
        stdout.write("INFO - Scheduler at:   tcp://10.0.0.7:8786\n")
        stdout.flush()
        return MagicMock()

    with patch.object(mgr, "_stop_existing_processes"), \
         patch("subprocess.Popen", side_effect=fake_popen) as popen:
        mgr.start_scheduler()

    cmd = popen.call_args.args[0]
    assert [os.path.basename(cmd[0]), *cmd[1:]] == ["dask", "scheduler"]
    assert os.path.exists(log_file)
    with open(mgr.scheduler_info_file) as f:
        assert json.load(f) == {"agent_scheduler_address": "tcp://10.0.0.7:8786"}

    with patch.object(mgr, "is_scheduler_started", return_value=True):
        assert mgr.get_config_data() == {
            "master_url": "tcp://10.0.0.7:8786",
            "web_ui_url": "http://10.0.0.7:8787",
        }


def test_worker_config_and_agent_args(workdir):
    mgr = DaskManager(workdir)
    mgr._setup_pilot_job({"name": "d1", "cores_per_node": 8, "gpus_per_node": 0})
    with open(mgr.worker_config_file) as f:
        assert json.load(f) == {"cores_per_node": "8", "gpus_per_node": "0"}
    args = mgr._get_saga_job_arguments()
    assert args[:2] == ["-m", "pilot.plugins.dask_v2.agent"]
    assert args[args.index("-n") + 1] == "d1"


def test_agent_launches_local_and_remote_workers(workdir):
    mgr = DaskManager(workdir)
    mgr._setup_pilot_job({"name": "d1", "cores_per_node": 2, "gpus_per_node": 1})
    with open(mgr.scheduler_info_file, "w") as f:
        json.dump({"agent_scheduler_address": "tcp://10.0.0.7:8786"}, f)

    with patch.object(DaskPilotAgent, "get_nodelist_from_resourcemanager",
                      return_value=["localhost", "node1"]):
        agent = DaskPilotAgent(workdir, mgr.scheduler_info_file, mgr.worker_config_file, "d1")
    with patch("pilot.plugins.dask_v2.agent.subprocess.Popen") as popen:
        agent.start_workers()

    def worker_args(name):
        return ["worker", "tcp://10.0.0.7:8786", "--nthreads=2", "--resources=CPU=2 GPU=1", f"--name={name}"]

    local, remote = [call.args[0] for call in popen.call_args_list]
    assert local[1:] == worker_args("d1-0")

    # Undo the two levels of shell parsing (login shell, then bash -c)
    assert remote[0] == "ssh" and remote[-2] == "node1"
    shell = shlex.split(remote[-1])
    assert shell[:2] == ["bash", "-ic"]
    assert shlex.split(shell[2])[1:] == worker_args("d1-1")


# ------------------------------------------------------------------ integration


@pytest.fixture(scope="module")
def dask_client():
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=False,
                           dashboard_address=None, name="pq-test-worker")
    client = Client(cluster)
    yield client
    client.close()
    cluster.close()


def square(x):
    return x * x


def fail():
    raise ValueError("expected failure")


def test_dask_submit_and_wait(dask_client, workdir):
    mgr = DaskManager(workdir)
    pcs = LocalPilotCompute(ExecutionEngine.DASK, workdir, dask_client, mgr)

    with patch("pilot.pilot_compute_service.time.sleep"):
        tasks = [pcs.submit_task(square, i, task_name=f"t{i}") for i in range(5)]
    assert all(isinstance(t, Future) for t in tasks)

    with patch("pilot.plugins.dask_v2.cluster.time.sleep"):
        pcs.wait_tasks(tasks)
    assert [t.result() for t in tasks] == [i * i for i in range(5)]


def test_dask_pilot_targeted_submit(dask_client, workdir):
    pcs = LocalPilotCompute(ExecutionEngine.DASK, workdir, dask_client, DaskManager(workdir))
    workers = dask_client.scheduler_info()["workers"]
    name = str(next(iter(workers.values()))["name"])
    fut = pcs.submit_task(square, 6, pilot=name)
    assert fut.result() == 36


def test_dask_run_and_failure_metrics(dask_client, workdir):
    pcs = LocalPilotCompute(ExecutionEngine.DASK, workdir, dask_client, DaskManager(workdir))
    with patch("pilot.pilot_compute_service.time.sleep"):
        assert pcs.run(square, 4) == 16
        bad = pcs.submit_task(fail, task_name="bad")
    distributed.wait([bad])
    with pytest.raises(ValueError, match="expected failure"):
        bad.result()

    with open(os.path.join(workdir, "metrics.csv")) as f:
        rows = {r["task_id"]: r for r in csv.DictReader(f)}
    assert rows["bad"]["status"] == "FAILED"
    assert "expected failure" in rows["bad"]["error_msg"]
