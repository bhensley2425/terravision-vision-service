from app.roof_seeding.google_metadata import (
    build_segment_metadata_lookup,
)


def test_metadata_lookup():

    lookup = build_segment_metadata_lookup(
        {
            "roofSegmentStats":[
                {
                    "segmentIndex":3,
                    "pitchDegrees":15,
                    "azimuthDegrees":92,
                    "statsAreaMeters2":74,
                    "groundAreaMeters2":70,
                    "yearlyEnergyDcKwh":8400,
                    "confidence":0.97,
                }
            ]
        }
    )

    plane = lookup[3]

    assert plane.pitch_degrees == 15
    assert plane.azimuth_degrees == 92
    assert plane.usable_area_m2 == 74
    assert plane.yearly_flux_kwh_kw == 8400
