"""
ingest.py — load, validate, and clean the NYC LL84 disclosure CSV.

Uses DuckDB for fast SQL filtering directly on the raw file (no full load),
then Polars for in-memory frame operations before saving to Parquet.
"""

import duckdb
import polars as pl
from pathlib import Path
from config import RAW_CSV, PROCESSED_PARQUET, TARGET_COL


# ── Column name normalization map (raw CSV headers → snake_case) ──────────────
RENAME_MAP = {
    "Property Name": "property_name",
    "Address 1 (self-reported)": "address",
    "Borough": "borough",
    "Primary Property Type - Self Selected": "property_type",
    "Year Built": "year_built",
    "Gross Floor Area - Buildings (ft²)": "gross_floor_area",
    "Site EUI (kBtu/ft²)": "site_eui",
    "Source EUI (kBtu/ft²)": "source_eui",
    "Total GHG Emissions (Metric Tons CO2e)": "ghg_emissions",
    "ENERGY STAR Score": "energy_star_score",
    "ENERGY STAR Certified": "energy_star_certified",
    "Largest Property Use Type": "largest_property_use_type",
    "Primary Fuel Type": "primary_fuel_type",
    "Number of Buildings - Self-reported": "number_of_buildings",
    "Occupancy": "occupancy",
}

EUI_MIN = 5.0      # kBtu/ft²/yr  — below this is almost certainly bad data
EUI_MAX = 1000.0   # extreme outliers skew training badly


def load_raw_duckdb(csv_path: Path = RAW_CSV) -> pl.DataFrame:
    """
    Use DuckDB to read the CSV and do initial column selection + range filtering
    entirely in SQL (no full load into Python memory).  Returns a Polars DataFrame.
    """
    con = duckdb.connect()

    # Build a column list that exists in the file
    # (disclosure CSV columns vary slightly by reporting year)
    available = con.execute(
        f"SELECT * FROM read_csv_auto('{csv_path}', sample_size=5) LIMIT 0"
    ).df().columns.tolist()

    select_cols = [c for c in RENAME_MAP.keys() if c in available]
    col_sql = ", ".join(f'"{c}"' for c in select_cols)

    query = f"""
        SELECT {col_sql}
        FROM read_csv_auto('{csv_path}', ignore_errors=True)
        WHERE "Site EUI (kBtu/ft²)" BETWEEN {EUI_MIN} AND {EUI_MAX}
          AND "Gross Floor Area - Buildings (ft²)" > 0
          AND "Year Built" BETWEEN 1800 AND 2024
    """
    arrow = con.execute(query).arrow()
    con.close()
    return pl.from_arrow(arrow)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """
    Rename columns, derive features, handle nulls, cast types.
    """
    # Rename only the columns that were actually loaded
    rename = {k: v for k, v in RENAME_MAP.items() if k in df.columns}
    df = df.rename(rename)

    # Derived feature: building age at time of most recent disclosure
    if "year_built" in df.columns:
        df = df.with_columns(
            (pl.lit(2024) - pl.col("year_built")).alias("building_age")
        )

    # Normalise string categoricals: strip whitespace, title-case
    for col in ["property_type", "borough", "primary_fuel_type", "largest_property_use_type"]:
        if col in df.columns:
            df = df.with_columns(
                pl.col(col).str.strip_chars().str.to_titlecase()
            )

    # Drop rows with null target
    if TARGET_COL in df.columns:
        df = df.filter(pl.col(TARGET_COL).is_not_null())

    return df


def load_or_build_parquet(
    csv_path: Path = RAW_CSV,
    parquet_path: Path = PROCESSED_PARQUET,
    force_rebuild: bool = False,
) -> pl.DataFrame:
    """
    If the cleaned Parquet already exists, load it (fast).
    Otherwise build it from the raw CSV and save.
    """
    if parquet_path.exists() and not force_rebuild:
        print(f"Loading cached Parquet from {parquet_path}")
        return pl.read_parquet(parquet_path)

    print(f"Building from CSV: {csv_path}")
    raw = load_raw_duckdb(csv_path)
    cleaned = clean(raw)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.write_parquet(parquet_path, compression="snappy")
    print(f"Saved {len(cleaned):,} rows → {parquet_path}")
    return cleaned


def quick_profile(df: pl.DataFrame) -> None:
    """Print a fast summary — use before ydata-profiling for a first look."""
    print(f"\nShape: {df.shape}")
    print(f"\nSchema:\n{df.schema}")
    print(f"\nDescriptive stats:\n{df.describe()}")
    nulls = df.null_count().transpose(include_header=True, header_name="col", column_names=["nulls"])
    print(f"\nNull counts:\n{nulls.filter(pl.col('nulls') > 0)}")


if __name__ == "__main__":
    df = load_or_build_parquet()
    quick_profile(df)
