"""Turn the raw downloads into monthly tables and check them.

Outputs in data/processed:
  cases_province_monthly.csv   province, month, DF, DHF, DSS, total
  cases_national_monthly.csv   month, DF, DHF, DSS, total
  climate_monthly.csv          month, rain_mm, temp_c, humidity_pct
and results/data_validation.txt. Nothing is filled in or smoothed; differences
between sources are reported, not corrected.
"""
import json
import re

import numpy as np
import pandas as pd

from .config import DISEASES, FIRST_YEAR, LAST_YEAR, PROCESSED, RAW, RESULTS
from .moh_parser import rows

AREA_ROWS = re.compile(r"region|zone|total", re.IGNORECASE)
# OpenDengue spellings that differ from the Ministry's beyond spacing and case.
ALIASES = {"TRAD": "TRAT", "KAMPAENGPHET": "KAMPHAENGPHET",
           "SAMUTPRAKARN": "SAMUTPRAKAN", "SAMUTSONGKHAM": "SAMUTSONGKHRAM",
           "PRACHUAPKHILIKHAN": "PRACHUAPKHIRIKHAN",
           "PHRANAKHONSIAYUDHYA": "PNAKHONSAYUTTHAYA", "PHACHINBURI": "PRACHINBURI"}


def province_key(name: str) -> str:
    key = re.sub(r"[^A-Z]", "", name.upper())
    return ALIASES.get(key, key)


def read_cases():
    records, notes = [], []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        months = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
        for disease in DISEASES:
            text = (RAW / "moh" / f"{disease}_{year}.rtf").read_text(
                encoding="cp874", errors="replace")
            provinces, printed_total = {}, None
            for name, total, monthly in rows(text):
                if sum(monthly) != total:
                    notes.append(f"{disease} {year} {name}: months sum to {sum(monthly)}, "
                                 f"row total says {total}")
                if name == "Total":
                    printed_total = np.array(monthly)
                elif not AREA_ROWS.search(name):
                    if name in provinces:
                        raise ValueError(f"{disease} {year}: {name} appears twice")
                    provinces[name] = monthly
            expected = 77 if year >= 2011 else 76
            if len(provinces) != expected:
                raise ValueError(f"{disease} {year}: {len(provinces)} provinces, "
                                 f"expected {expected}")
            summed = np.sum(list(provinces.values()), axis=0)
            if printed_total is None:
                raise ValueError(f"{disease} {year}: no national Total row")
            if not np.array_equal(summed, printed_total):
                notes.append(f"{disease} {year}: provinces minus printed national row by "
                             f"month = {(summed - printed_total).tolist()}")
            records += [(p, m, disease, v) for p, values in provinces.items()
                        for m, v in zip(months, values)]
    long = pd.DataFrame(records, columns=["province", "month", "disease", "cases"])
    wide = long.pivot_table(index=["province", "month"], columns="disease",
                            values="cases").astype(int)
    wide.columns.name = None
    wide["total"] = wide[list(DISEASES)].sum(axis=1)
    return wide.reset_index(), notes


def cross_check(provinces):
    """Compare the Ministry's DF counts with OpenDengue V1.4, province by month."""
    od = pd.read_csv(RAW / "opendengue_v1_4_tha.csv")
    od = od[(od.S_res == "Admin1") & (od.T_res == "Month")
            & od.Year.between(FIRST_YEAR, LAST_YEAR)]
    od = od.assign(key=od.adm_1_name.map(province_key),
                   month=pd.to_datetime(od.calendar_start_date))
    ministry = provinces.assign(key=provinces.province.map(province_key))
    merged = ministry.merge(od[["key", "month", "dengue_total"]],
                            on=["key", "month"], how="outer")
    matched = merged.dropna(subset=["DF", "dengue_total"])
    same = matched.DF == matched.dengue_total
    yearly = matched.groupby(matched.month.dt.year)[["DF", "dengue_total", "total"]].sum()
    lines = [f"Province-months in both sources: {len(matched)} of {len(merged)}",
             f"DF identical to OpenDengue dengue_total: {same.sum()} ({same.mean():.2%})",
             "",
             "Year, Ministry DF, OpenDengue dengue_total, Ministry DF+DHF+DSS:"]
    lines += [f"  {y}  {r.DF:>7.0f}  {r.dengue_total:>7.0f}  {r.total:>7.0f}"
              for y, r in yearly.iterrows()]
    return lines


def climate_monthly():
    points = pd.read_csv(RAW / "climate" / "points.csv")
    weighted = 0
    for point in points.itertuples():
        daily = json.loads((RAW / "climate" / f"point_{point.point}.json")
                           .read_text(encoding="utf-8"))["daily"]
        frame = pd.DataFrame(daily).set_index("time")
        frame.index = pd.to_datetime(frame.index)
        if frame.isna().any().any():
            raise ValueError(f"missing climate values at {point.province}")
        monthly = frame.resample("MS").agg({"precipitation_sum": "sum",
                                            "temperature_2m_mean": "mean",
                                            "relative_humidity_2m_mean": "mean"})
        weighted = weighted + monthly * point.provinces
    monthly = weighted / points.provinces.sum()
    monthly.columns = ["rain_mm", "temp_c", "humidity_pct"]
    monthly.index.name = "month"
    return monthly


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    provinces, notes = read_cases()
    national = provinces.groupby("month")[[*DISEASES, "total"]].sum()
    provinces.to_csv(PROCESSED / "cases_province_monthly.csv", index=False)
    national.to_csv(PROCESSED / "cases_national_monthly.csv")
    climate_monthly().to_csv(PROCESSED / "climate_monthly.csv")
    report = ["DATA VALIDATION", "",
              f"National series: {len(national)} months, "
              f"{national.index.min():%Y-%m} to {national.index.max():%Y-%m}", "",
              *cross_check(provinces), "",
              f"Internal inconsistencies in the Ministry files: {len(notes)}", *notes]
    (RESULTS / "data_validation.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


def load_national() -> pd.Series:
    frame = pd.read_csv(PROCESSED / "cases_national_monthly.csv",
                        index_col="month", parse_dates=True)
    return frame["total"].asfreq("MS").astype(float)


if __name__ == "__main__":
    main()
