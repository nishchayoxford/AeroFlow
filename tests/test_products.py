import numpy as np


def test_streamfunction():
    from engineering.plots import streamfunction

    # Four faces across the cut and two layers. Ordered internal faces not assumed.
    owner = np.array([0, 0, 1, 2, 4, 5, 6])
    neighbour = np.array([3, 1, 2, 3, 5, 6, 7])
    flux = np.array([0.7, 1, 2, 3, 4, 5, 6])
    psi = streamfunction(2, 4, 1, owner, neighbour, flux)
    np.testing.assert_allclose(psi, [[0, 0, 0], [1, 2, 3], [5, 7, 9]])


def test_separation_sign():
    from engineering.plots import reversal

    x = np.array([0.1, 0.2, 0.3, 0.4])
    cf = np.array([-1.0, 0.1, 0.1, -0.3])
    np.testing.assert_allclose(reversal(x, cf), [0.325])


def test_plot_from_simulation(tmp_path):
    from aeroflow.figures import flow_plot
    from aeroflow.study import record

    record(tmp_path / "tiny", dict(n=32, end=0.025, stride=1))
    flow_plot(tmp_path / "tiny/flow.npz", tmp_path)
    assert (tmp_path / "wake.png").stat().st_size > 1000


def test_native_plot_data(tmp_path):
    from engineering.plots import nodes, polar

    a = np.full((3, 10), 2.0)
    f = nodes(a, 2, True)
    assert f.shape == (4, 11) and np.all(f[0, 2:-2] == 0) and np.all(f[1:] == 2.0)
    rows = [
        dict(settled=True, alpha=4.11, cl=0.44, cd=0.009, cl_exp=0.4397, cd_exp=0.00879),
        dict(settled=False, alpha=18.18, cl=2.0, cd=0.6, cl_exp=1.1886, cd_exp=0.25194),
    ]
    selected = polar(rows, tmp_path)
    assert selected == [4.11] and (tmp_path / "performance.pdf").exists()


def test_exterior_traversal():
    from engineering.plots import exterior

    a = np.arange(4 * 5 * 2).reshape(4, 5, 2)
    edge = exterior(a)
    assert np.array_equal(edge[0], a[0, 0]) and np.array_equal(edge[-1], a[0, -1])
    assert np.array_equal(edge[3:8], a[-1])
