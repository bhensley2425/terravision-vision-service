from app.roof_seeding.google_metadata import (
    build_segment_metadata_lookup,
)


def test_google_metadata_lookup():

    lookup = build_segment_metadata_lookup(
        {
            "roofSegmentStats":[
                {
                    "segmentIndex":4,
                    "pitchDegrees":12.4,
                    "azimuthDegrees":83.1,
                    "statsAreaMeters2":64.5,
                    "groundAreaMeters2":61.2,
                    "yearlyEnergyDcKwh":8250,
                    "confidence":0.96,
                }
            ]
        }
    )

    assert 4 in lookup

    plane = lookup[4]

    assert plane.pitch_degrees == 12.4
    assert plane.azimuth_degrees == 83.1
    assert plane.usable_area_m2 == 64.5
    assert plane.google_confidence == 0.96
