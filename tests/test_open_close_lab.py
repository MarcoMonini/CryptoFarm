from scripts import open_close_lab


def test_selfcheck():
    open_close_lab._selfcheck()


def test_the_grid_is_the_declared_one():
    """The grid is fixed before looking: a change has to be a deliberate edit, not a drift."""
    assert len(open_close_lab.GRIGLIA) == 21
    assert open_close_lab.PERIODI["avanti"] == (open_close_lab.FINE_CONFERMA, None)
