"""Guard the minimum Ray / Dask versions this release is built and tested against."""
import sys

import dask
import distributed
import ray
from packaging.version import Version

MIN_RAY = Version("2.61.0")
MIN_DASK = Version("2026.11.0")


def test_python_version():
    assert sys.version_info >= (3, 12)


def test_ray_version():
    assert Version(ray.__version__) >= MIN_RAY


def test_dask_version():
    assert Version(dask.__version__) >= MIN_DASK
    assert Version(distributed.__version__) >= MIN_DASK
