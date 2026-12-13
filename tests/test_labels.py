"""Label and eligibility tests on small hand-made races."""
import numpy as np
import pandas as pd

from vpw import labels


def make_race(driver="AAA", n_laps=20, stop_laps=(10,), compound_after="HARD",
              record_pit=True, stint_lag=0, season=2024, rnd=1, track_status=None):
    """One driver, one race. A stop at the end of lap s means a new stint from lap s+1
    (or s+1+stint_lag if the data updates late)."""
    rows, stint, tyre = [], 1, 3
    changes = {s + 1 + stint_lag for s in stop_laps}
    for lap in range(1, n_laps + 1):
        if lap in changes:
            stint, tyre = stint + 1, 1
        rows.append({
            "season": season, "round": rnd, "Driver": driver, "LapNumber": float(lap),
            "Stint": float(stint), "TyreLife": float(tyre),
            "Compound": "MEDIUM" if stint == 1 else compound_after,
            "PitInTime": pd.Timedelta(seconds=lap * 90) if (record_pit and lap in stop_laps) else pd.NaT,
            "PitOutTime": pd.Timedelta(seconds=lap * 90 + 20) if (lap - 1 in stop_laps) else pd.NaT,
            "TrackStatus": (track_status or {}).get(lap, "1"),
        })
        tyre += 1
    df = pd.DataFrame(rows)
    for c in ("PitInTime", "PitOutTime"):
        df[c] = pd.Series([v if isinstance(v, pd.Timedelta) else pd.NaT for v in df[c]],
                          dtype="timedelta64[ns]")
    return df


def build(df):
    return labels.add_label(labels.add_pit_events(df))


def row(df, lap):
    return df[df["LapNumber"] == lap].iloc[0]


def test_three_laps_before_stop_are_positive():
    df = build(make_race(stop_laps=(10,)))
    assert [row(df, l)["pit_next3"] for l in (6, 7, 8, 9, 10, 11)] == [0, 1, 1, 1, 0, 0]


def test_stop_lap_and_out_lap_not_eligible():
    df = build(make_race(stop_laps=(10,)))
    ok = labels.eligibility_mask(df)
    assert not ok[df["LapNumber"] == 10].iloc[0]   # pit-in lap
    assert not ok[df["LapNumber"] == 11].iloc[0]   # out-lap
    assert ok[df["LapNumber"] == 12].iloc[0]


def test_last_three_laps_not_eligible_without_stop():
    df = build(make_race(n_laps=20, stop_laps=(10,)))
    ok = labels.eligibility_mask(df)
    assert ok[df["LapNumber"] == 17].iloc[0]
    assert not ok[df["LapNumber"].isin([18, 19, 20])].any()


def test_lap_one_not_eligible():
    df = build(make_race())
    assert not labels.eligibility_mask(df)[df["LapNumber"] == 1].iloc[0]


def test_stop_without_pit_record_is_inferred():
    df = build(make_race(stop_laps=(10,), record_pit=False))
    assert row(df, 10)["tyre_stop"] and row(df, 10)["stop_inferred"]
    assert row(df, 8)["pit_next3"] == 1


def test_drive_through_is_not_a_tyre_stop():
    df = make_race(stop_laps=(), n_laps=20)
    df.loc[df["LapNumber"] == 8, "PitInTime"] = pd.Timedelta(seconds=700)  # no tyre change
    df = build(df)
    assert not row(df, 8)["tyre_stop"] and row(df, 8)["non_tyre_pit"]
    assert row(df, 6)["pit_next3"] == 0


def test_lagging_stint_update_is_linked_and_marked_stale():
    df = build(make_race(stop_laps=(10,), stint_lag=3))
    assert row(df, 10)["tyre_stop"] and not row(df, 10)["stop_inferred"]
    assert df["tyre_stop"].sum() == 1
    assert row(df, 12)["stale_tyre_data"]
    assert not labels.eligibility_mask(df)[df["LapNumber"] == 12].iloc[0]


def test_red_flag_in_window_not_eligible():
    df = build(make_race(stop_laps=(), track_status={9: "5"}))
    ok = labels.eligibility_mask(df)
    assert not ok[df["LapNumber"].isin([6, 7, 8, 9])].any()
    assert ok[df["LapNumber"] == 5].iloc[0]


def test_wet_race_not_eligible():
    df = make_race(stop_laps=(10,), compound_after="INTERMEDIATE")
    assert not labels.eligibility_mask(build(df)).any()


def test_label_uses_only_tyre_stops_of_same_driver():
    a = make_race(driver="AAA", stop_laps=(10,))
    b = make_race(driver="BBB", stop_laps=(15,))
    df = build(pd.concat([a, b]))
    bb = df[df["Driver"] == "BBB"]
    assert bb[bb["LapNumber"] == 8]["pit_next3"].iloc[0] == 0
    assert np.array_equal(
        bb[bb["LapNumber"].isin([12, 13, 14])]["pit_next3"].values, [1, 1, 1]
    )


def test_pit_entry_on_last_lap_before_race_end_is_unverified():
    df = make_race(stop_laps=(), n_laps=12)
    df["total_laps"] = 20  # driver stops appearing after lap 12; race goes on to 20
    df.loc[df["LapNumber"] == 12, "PitInTime"] = pd.Timedelta(seconds=1100)
    df = build(df)
    assert row(df, 12)["stop_unverified"]
    ok = labels.eligibility_mask(df)
    assert not ok[df["LapNumber"].isin([9, 10, 11])].any()   # windows end in the unverified stop
    assert ok[df["LapNumber"] == 8].iloc[0]


def test_pit_lane_pass_with_stint_increment_but_same_tyres_is_not_a_stop():
    # FastF1 bumps the stint number but the tyre age keeps counting (safety car pit-lane pass)
    df = make_race(stop_laps=(), n_laps=20, track_status={12: "4", 13: "4"})
    df.loc[df["LapNumber"] == 12, "PitInTime"] = pd.Timedelta(seconds=1100)
    df.loc[df["LapNumber"] >= 13, "Stint"] = 2.0
    df.loc[df["LapNumber"] == 13, "PitOutTime"] = pd.Timedelta(seconds=1200)
    df = build(df)
    assert not row(df, 12)["tyre_stop"] and row(df, 12)["non_tyre_pit"]
    assert df["tyre_stop"].sum() == 0
    assert row(df, 10)["pit_next3"] == 0


def test_green_flag_stop_onto_used_set_of_same_compound_is_a_stop():
    # e.g. Sainz, Mexico 2025: used softs whose age happens to continue the count
    df = make_race(stop_laps=(), n_laps=20)
    df.loc[df["LapNumber"] == 12, "PitInTime"] = pd.Timedelta(seconds=1100)
    df.loc[df["LapNumber"] >= 13, "Stint"] = 2.0
    df = build(df)
    assert row(df, 12)["tyre_stop"]
    assert row(df, 10)["pit_next3"] == 1


def test_new_set_with_same_age_counts_as_a_stop():
    # e.g. Albon, Baku 2025 lap 1: new mediums, tyre age 1 -> 1 (not +1)
    df = make_race(stop_laps=(), n_laps=20, track_status={5: "4", 6: "4"})
    df.loc[df["LapNumber"] == 5, "PitInTime"] = pd.Timedelta(seconds=500)
    df.loc[df["LapNumber"] >= 6, "Stint"] = 2.0
    df.loc[df["LapNumber"] >= 6, "TyreLife"] = df.loc[df["LapNumber"] >= 6, "LapNumber"] - 1.0 + 6 - 6
    df = build(df)
    assert row(df, 5)["tyre_stop"]
