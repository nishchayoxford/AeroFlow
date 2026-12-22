import pytest


def test_declared_case():
    from engineering.series import check

    check("sst4", dict(level="medium", alpha=4.11, steps=1600))
    with pytest.raises(ValueError):
        check("sst4", dict(level="medium", alpha=4.1, steps=1600))
    with pytest.raises(ValueError):
        check("sst4fine", dict(level="medium", alpha=4.11, steps=1600))
