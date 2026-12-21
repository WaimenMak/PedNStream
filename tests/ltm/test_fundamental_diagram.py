"""The fundamental diagram module, and its old location pednstream.utils.functions."""

import subprocess
import sys

import pytest

from pednstream.ltm import fundamental_diagram
from pednstream.ltm.fundamental_diagram import BiDirectionalFd, cal_link_flow_kv


@pytest.mark.parametrize("model_type", ["greenshields", "yperman", "smulders"])
def test_bidirectional_fd_speed_drops_to_zero_at_jam_density(model_type):
    fd = BiDirectionalFd(v_f=1.2, k_critical=2.0, k_jam=6.0, model_type=model_type, bi_factor=1)
    assert fd(6.0, 0.0) == 0
    assert fd(3.0, 3.0) == 0  # the opposite direction counts with bi_factor
    assert 0 < fd(3.0, 0.0) < 1.2


def test_bidirectional_fd_free_flow_below_critical_density():
    fd = BiDirectionalFd(v_f=1.2, k_critical=2.0, k_jam=6.0)
    assert fd(1.0, 0.5) == 1.2


def test_bidirectional_fd_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model type"):
        BiDirectionalFd(v_f=1.2, k_critical=2.0, k_jam=6.0, model_type="nope")(1.0, 0.0)


def test_link_flow_is_speed_times_density():
    assert cal_link_flow_kv(2.0, 1.5) == 3.0


def test_old_import_path_still_works_and_warns():
    with pytest.warns(DeprecationWarning, match="pednstream.ltm.fundamental_diagram"):
        from pednstream.utils.functions import BiDirectionalFd as OldBiDirectionalFd
    assert OldBiDirectionalFd is BiDirectionalFd


def test_old_module_reexports_every_public_name():
    import pednstream.utils.functions as old

    for name in old.__all__:
        with pytest.warns(DeprecationWarning):
            assert getattr(old, name) is getattr(fundamental_diagram, name)
    with pytest.raises(AttributeError):
        old.not_a_name  # noqa: B018


def test_importing_the_old_module_does_not_warn():
    """Only using a moved name warns, so `import pednstream.utils...` stays silent."""
    code = "import pednstream.utils, pednstream.utils.functions"
    subprocess.run([sys.executable, "-W", "error::DeprecationWarning", "-c", code], check=True)
