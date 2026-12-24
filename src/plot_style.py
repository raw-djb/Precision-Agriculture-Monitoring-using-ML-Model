"""One figure style for the whole project."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

CLASS_COLORS = {"Optimal": "#009E73", "Dry_Stress": "#E69F00", "Adverse": "#CC79A7",
                "High_Humidity": "#0072B2", "Heat_Stress": "#D55E00"}
UNITS = {"air_temperature_c": "°C", "soil_temperature_c": "°C", "relative_humidity_pct": "%",
         "soil_moisture_pct": "%", "leaf_wetness_pct": "%", "battery_level_pct": "%", "soil_ph": "pH",
         "soil_ec_ds_m": "dS/m", "nitrogen_mg_kg": "mg/kg", "phosphorus_mg_kg": "mg/kg",
         "potassium_mg_kg": "mg/kg", "atmospheric_pressure_hpa": "hPa", "solar_radiation_w_m2": "W/m²",
         "light_intensity_lux": "lux", "wind_speed_m_s": "m/s", "wind_direction_deg": "degrees",
         "rainfall_mm": "mm", "co2_ppm": "ppm", "evapotranspiration_mm": "mm", "latitude": "degrees",
         "longitude": "degrees", "signal_strength_dbm": "dBm"}
FIGURES = C.ROOT / "results" / "figures"
EDA_TABLES = C.ROOT / "results" / "tables" / "eda"

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
                     "figure.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False})


def label(col):
    """Readable axis label with the unit implied by the column name."""
    name = col
    for suffix in ["_mg_kg", "_ds_m", "_w_m2", "_m_s", "_c", "_pct", "_hpa", "_lux", "_deg", "_mm", "_ppm", "_dbm"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = name.replace("_", " ")
    return f"{name} ({UNITS[col]})" if col in UNITS else name


def save(fig, folder, name):
    (FIGURES / folder).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / folder / name, bbox_inches="tight")
    plt.close(fig)


def grid(n, ncols=3, w=4.2, h=2.8):
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    return fig, list(axes.flat[:n])
