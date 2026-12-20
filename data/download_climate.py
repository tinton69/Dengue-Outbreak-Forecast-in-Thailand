"""Download daily climate from the Open-Meteo historical archive into data/raw.

The free API counts a 23-year daily request as about 600 calls, so all 77
provinces would exceed the daily limit. Instead the 77 province centroids are
grouped into 8 clusters; each cluster is sampled at its most central province
centroid and weighted by how many provinces it holds.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from shapely.geometry import shape
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dengue.config import CLIMATE_END, CLIMATE_START, RAW  # noqa: E402

URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = "precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean"
POINTS = 8


def sampling_points() -> pd.DataFrame:
    features = json.loads((RAW / "tha_adm1.geojson").read_text(encoding="utf-8"))["features"]
    centres = [shape(f["geometry"]).centroid for f in features]
    xy = np.array([[c.x, c.y] for c in centres])
    clusters = KMeans(n_clusters=POINTS, n_init=20, random_state=0).fit(xy)
    rows = []
    for k in range(POINTS):
        members = np.flatnonzero(clusters.labels_ == k)
        distance = np.linalg.norm(xy[members] - clusters.cluster_centers_[k], axis=1)
        chosen = members[distance.argmin()]
        rows.append({"point": k, "province": features[chosen]["properties"]["shapeName"],
                     "lat": round(xy[chosen, 1], 4), "lon": round(xy[chosen, 0], 4),
                     "provinces": len(members)})
    return pd.DataFrame(rows)


def download(point) -> None:
    target = RAW / "climate" / f"point_{point.point}.json"
    if target.exists():
        return
    params = {"latitude": point.lat, "longitude": point.lon, "daily": VARIABLES,
              "start_date": CLIMATE_START, "end_date": CLIMATE_END,
              "timezone": "Asia/Bangkok"}
    for attempt in range(8):
        response = requests.get(URL, params=params, timeout=180)
        if response.status_code == 200:
            target.write_text(response.text, encoding="utf-8")
            print(f"climate: {point.province} done", flush=True)
            return
        if response.status_code != 429:
            response.raise_for_status()
        reason = response.json().get("reason", "")
        if "Daily" in reason:
            raise RuntimeError("Open-Meteo daily limit reached; rerun tomorrow. "
                               "Points already downloaded are kept.")
        wait = 600 if "Hourly" in reason else 65
        print(f"climate: rate limited, waiting {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"could not download climate for {point.province}")


def main():
    (RAW / "climate").mkdir(parents=True, exist_ok=True)
    points = sampling_points()
    points.to_csv(RAW / "climate" / "points.csv", index=False)
    for point in points.itertuples():
        download(point)
    print(f"climate: {len(points)} points in {RAW / 'climate'}")


if __name__ == "__main__":
    main()
