import pytest

from pilot.pilot_compute_service import PilotComputeBase


class LocalPilotCompute(PilotComputeBase):
    """PilotComputeBase bound to a pre-created local client/cluster manager."""

    def __init__(self, execution_engine, working_directory, client, cluster_manager):
        super().__init__(execution_engine, working_directory)
        self.client = client
        self.cluster_manager = cluster_manager

    def get_client(self):
        return self.client


@pytest.fixture
def workdir(tmp_path):
    d = tmp_path / "pcs"
    d.mkdir()
    return str(d)
