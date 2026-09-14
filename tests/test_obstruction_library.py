from app.obstruction_intelligence.models import (
    OBSTRUCTION_LIBRARY,
)

def test_library():

    assert "water tank" in OBSTRUCTION_LIBRARY
    assert "hvac" in OBSTRUCTION_LIBRARY
    assert "lift room" in OBSTRUCTION_LIBRARY

    assert (
        OBSTRUCTION_LIBRARY["water tank"].default_height_m
        == 1.8
    )
