from __future__ import annotations

import json
import numpy as np
import pandas as pd
import requests

PANEL_SPECS: dict[str, dict[str, float]] = {
    "N-Type TOPCon": {"temp_coeff": -0.0030, "base_pr": 0.83},
    "Mono PERC": {"temp_coeff": -0.0038, "base_pr": 0.80},
    "Bifacial": {"temp_coeff": -0.0032, "base_pr": 0.85},
}

MONTH_NAMES: list[str] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def fetch_backyear_daily(
    latitude: float,
    longitude: float,
    year: int = 2025,
) -> pd.DataFrame:
    """Fetch daily GHI & T2M from NASA POWER for back-year replay (with offline fallback)."""
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=ALLSKY_SFC_SW_DWN,T2M&community=RE"
        f"&longitude={longitude}&latitude={latitude}"
        f"&start={year}0101&end={year}1231&format=JSON"
    )
    try:
        resp = requests.get(url, timeout=12)
        resp.raise_for_status()
        params = resp.json()["properties"]["parameter"]
        ghi = params["ALLSKY_SFC_SW_DWN"]
        t2m = params["T2M"]
        rows = [
            {"date": pd.to_datetime(k), "ghi": float(v), "t2m": float(t2m.get(k, 25.0))}
            for k, v in ghi.items()
            if float(v) >= 0
        ]
        df = pd.DataFrame(rows).sort_values("date")
        if not df.empty:
            df["source"] = f"NASA_POWER_{year}"
            return df
    except Exception:
        pass

    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    lat_scale = max(0.75, min(1.15, 1.0 - abs(abs(latitude) - 30.0) * 0.008))
    doy = dates.dayofyear.to_numpy()
    ghi = (5.2 + 1.6 * np.sin(2 * np.pi * (doy - 80) / 365.25)) * lat_scale
    t2m = 24.0 + 10.0 * np.sin(2 * np.pi * (doy - 105) / 365.25)
    return pd.DataFrame({"date": dates, "ghi": ghi, "t2m": t2m, "source": "OFFLINE_FALLBACK"})


def predict_generation(
    latitude: float,
    longitude: float,
    capacity_kw: float,
    panel_type: str = "N-Type TOPCon",
    system_type: str = "Hybrid",
    *,
    back_year: int = 2025,
    shading_factor: float = 1.0,
    monthly_bill_kwh: float = 600.0,
    tariff_import_pkr: float = 58.0,
    tariff_export_pkr: float = 20.0,
) -> dict:
    """Back-year historical solar generation & savings estimate."""
    spec = PANEL_SPECS.get(panel_type, PANEL_SPECS["N-Type TOPCon"])
    df = fetch_backyear_daily(float(latitude), float(longitude), year=int(back_year))

    temp_derate = np.clip(
        1.0 + spec["temp_coeff"] * np.maximum(df["t2m"].to_numpy() - 25.0, 0.0),
        0.82,
        1.0,
    )
    daily_pr = spec["base_pr"] * float(shading_factor) * temp_derate
    df["kwh"] = float(capacity_kw) * df["ghi"].to_numpy() * daily_pr

    monthly_series = df.groupby(df["date"].dt.strftime("%B"))["kwh"].sum()
    monthly_generation = {
        month: round(float(monthly_series.get(month, 0.0)), 1) for month in MONTH_NAMES
    }

    export_rate = 0.0 if system_type == "Isolated" else float(tariff_export_pkr)
    annual_savings = 0.0
    for gen_val in monthly_generation.values():
        self_kwh = min(gen_val, float(monthly_bill_kwh))
        export_kwh = 0.0 if system_type == "Isolated" else max(gen_val - self_kwh, 0.0)
        annual_savings += (self_kwh * float(tariff_import_pkr)) + (export_kwh * export_rate)

    return {
        "back_year": int(back_year),
        "data_source": str(df["source"].iloc[0]),
        "monthly_generation": monthly_generation,
        "annual_generation_kwh": round(sum(monthly_generation.values()), 1),
        "annual_savings": round(annual_savings, 0),
    }


if __name__ == "__main__":
    # Dummy input (Akora Khattak, 10 kW dummy capacity, 2025 back-year)
    result = predict_generation(
        latitude=34.0033,
        longitude=72.1266,
        capacity_kw=10.0,
        panel_type="N-Type TOPCon",
        system_type="Hybrid",
        back_year=2025,
        shading_factor=0.95,
        monthly_bill_kwh=600.0,
        tariff_import_pkr=58.0,
        tariff_export_pkr=20.0,
    )
    print(json.dumps(result, indent=2))
