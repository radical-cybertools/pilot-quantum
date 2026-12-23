import socket
from unittest.mock import patch

import pytest

from pilot.util.ssh_utils import get_localhost


def test_get_localhost_uses_resolved_hostname():
    with patch("socket.gethostbyname", return_value="10.0.0.5"):
        assert get_localhost() == "10.0.0.5"


@pytest.mark.parametrize("lookup", [
    {"side_effect": socket.gaierror(8, "nodename nor servname provided, or not known")},
    {"return_value": "127.0.1.1"},
])
def test_get_localhost_falls_back_to_outbound_ip(lookup):
    with patch("socket.gethostbyname", **lookup), patch("socket.socket") as sock:
        sock.return_value.__enter__.return_value.getsockname.return_value = ("192.168.0.7", 50000)
        assert get_localhost() == "192.168.0.7"


def test_get_localhost_without_network():
    with patch("socket.gethostbyname", side_effect=socket.gaierror()), \
         patch("socket.socket") as sock:
        sock.return_value.__enter__.return_value.connect.side_effect = OSError("Network is unreachable")
        assert get_localhost() == "127.0.0.1"
