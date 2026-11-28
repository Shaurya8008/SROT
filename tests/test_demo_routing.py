"""Ward routing uses the official zone mapping and simulated inboxes."""

from app.demo_routing import route_location, routing_data


def test_all_wards_have_one_demo_office():
    wards, _ = routing_data()
    assert len(wards) == 250
    assert set(wards.ward.astype(int)) == set(range(1, 251))
    assert wards.demo_office.notna().all()
    assert wards.demo_office.nunique() == 12
    zones = wards.set_index(wards.ward.astype(int)).mcd_zone
    assert zones.loc[1] == "Narela"
    assert zones.loc[206] == "Shahdara South"
    assert zones.loc[240] == "Shahdara North"
    first = wards.iloc[0]
    route = route_location(first.lat, first.lon)
    assert route["ward"] == str(first.ward)
    assert route["mcd_zone"] == first.mcd_zone
    assert route["assigned_office"] == first.demo_office
