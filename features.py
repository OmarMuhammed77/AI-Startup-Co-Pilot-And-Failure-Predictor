"""Turn raw startup fields into the 23 model features (same logic as notebook 03)."""
import numpy as np
import pandas as pd

RAW_COLUMNS = ["category_list", "funding_total_usd", "country_code", "state_code", "region", "city",
               "funding_rounds", "founded_at", "first_funding_at", "last_funding_at"]


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """raw needs the RAW_COLUMNS (dates may be missing/None). An optional 'status' column is kept."""
    df = raw.copy()
    df = df.drop(columns=[c for c in ["permalink", "name", "homepage_url"] if c in df.columns])

    df["funding_total_usd"] = pd.to_numeric(df["funding_total_usd"], errors="coerce")
    for col in ["founded_at", "first_funding_at", "last_funding_at"]:
        df[col] = pd.to_datetime(df[col], format="mixed", dayfirst=False, errors="coerce")
        df.loc[df[col] > pd.Timestamp.today(), col] = pd.NaT

    if "status" in df.columns:
        df["status"] = df["status"].str.strip().str.lower()
    df["country_code"] = df["country_code"].astype("string").str.strip().str.upper().replace("", pd.NA)
    df["category_list"] = df["category_list"].astype("string").str.strip().str.lower().replace("", pd.NA)
    for col in ["state_code", "region", "city"]:
        df[col] = df[col].astype("string").str.strip().str.lower().replace("", np.nan)
    df["country_code"] = df["country_code"].fillna("UNKNOWN")
    df["category_list"] = df["category_list"].fillna("unknown")

    df["founded_year"] = df["founded_at"].dt.year
    df["founded_month"] = df["founded_at"].dt.month
    df["first_funding_year"] = df["first_funding_at"].dt.year
    df["last_funding_year"] = df["last_funding_at"].dt.year
    df["time_to_first_funding"] = (df["first_funding_at"] - df["founded_at"]).dt.days
    df.loc[df["time_to_first_funding"] < 0, "time_to_first_funding"] = np.nan
    df["age_at_last_funding"] = (df["last_funding_at"] - df["founded_at"]).dt.days / 365.25
    df.loc[df["age_at_last_funding"] < 0, "age_at_last_funding"] = np.nan
    df["funding_duration"] = (df["last_funding_at"] - df["first_funding_at"]).dt.days
    df.loc[df["funding_duration"] < 0, "funding_duration"] = np.nan

    df["average_funding_per_round"] = df["funding_total_usd"] / df["funding_rounds"].replace(0, np.nan)
    df["has_multiple_funding_rounds"] = (df["funding_rounds"] > 1).astype(int)

    def extract_categories(v):
        if pd.isna(v) or v == "unknown":
            return []
        return list(dict.fromkeys(c.strip() for c in v.split("|") if c.strip() and c.strip() != "unknown"))

    cats = df["category_list"].apply(extract_categories)
    df["number_of_categories"] = cats.apply(lambda x: len(x) if x else np.nan)
    df["has_multiple_categories"] = (df["number_of_categories"] > 1).astype(int).where(df["number_of_categories"].notna())
    df["primary_category"] = cats.apply(lambda x: x[0] if x else "unknown")

    df["is_funding_missing"] = df["funding_total_usd"].isna().astype(int)
    df["is_founded_date_missing"] = df["founded_at"].isna().astype(int)
    df["is_country_missing"] = df["country_code"].eq("UNKNOWN").astype(int)
    df["is_category_missing"] = (cats.apply(len) == 0).astype(int)

    return df.drop(columns=["founded_at", "first_funding_at", "last_funding_at"])
