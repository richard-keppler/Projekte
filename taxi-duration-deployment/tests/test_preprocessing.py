import pandas as pd

from src.preprocessing import FEATURES, TARGET, clean_data, convert_hour_weekday


def make_trip(pickup, dropoff, distance=2.0, fare=10.0):
    return {
        "VendorID": 1,
        "passenger_count": 1,
        "store_and_fwd_flag": "N",
        "tpep_pickup_datetime": pd.Timestamp(pickup),
        "tpep_dropoff_datetime": pd.Timestamp(dropoff),
        "PULocationID": 142,
        "DOLocationID": 236,
        "trip_distance": distance,
        "fare_amount": fare,
    }


def test_convert_hour_weekday():
    df = pd.DataFrame({"tpep_pickup_datetime": [pd.Timestamp("2025-01-10 08:30:00")]})
    df = convert_hour_weekday(df)
    assert df.loc[0, "pickup_hour"] == 8
    assert df.loc[0, "pickup_dayofweek"] == 4  # Friday


def test_clean_data():
    trips = pd.DataFrame([
        make_trip("2025-01-10 08:00", "2025-01-10 08:20"),                # kept, 20 min
        make_trip("2024-12-31 23:50", "2025-01-01 00:10"),                # dropped: pickup before January
        make_trip("2025-01-31 23:50", "2025-02-01 00:10"),                # dropped: dropoff after January
        make_trip("2025-01-10 09:00", "2025-01-10 09:20", distance=0),    # dropped: zero distance
        make_trip("2025-01-10 10:00", "2025-01-10 10:00:30"),             # dropped: shorter than 1 min
        make_trip("2025-01-10 11:00", "2025-01-10 12:30"),                # dropped: longer than 60 min
        make_trip("2025-01-10 13:00", "2025-01-10 13:20", fare=-5),       # dropped: negative fare
        make_trip("2025-01-10 14:00", "2025-01-10 14:10", distance=50),   # dropped: 300 mph
    ])
    df = clean_data(trips)
    assert list(df.columns) == FEATURES + [TARGET]
    assert len(df) == 1
    assert df[TARGET].iloc[0] == 20
