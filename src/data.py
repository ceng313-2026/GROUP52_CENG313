"""Data loading and preprocessing for the Rohlik Sales Forecasting Challenge v2."""

import os
import warnings
import subprocess
import zipfile

import numpy as np
import pandas as pd

COMPETITION = "rohlik-sales-forecasting-challenge-v2"

DISCOUNT_COLS = [f"type_{i}_discount" for i in range(7)]
CATEGORY_COLS = ["L1_category_name_en", "L2_category_name_en",
                 "L3_category_name_en", "L4_category_name_en"]
CALENDAR_FLAGS = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays"]


def download_data(data_dir="data"):
    """Download and unzip the competition files with the Kaggle API.

    Requires a valid ~/.kaggle/kaggle.json and the competition rules to be
    accepted on the Kaggle website.
    """
    os.makedirs(data_dir, exist_ok=True)
    if os.path.exists(os.path.join(data_dir, "sales_train.csv")):
        print("Data already present, skipping download.")
        return
    subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", data_dir],
                   check=True)
    with zipfile.ZipFile(os.path.join(data_dir, f"{COMPETITION}.zip")) as zf:
        zf.extractall(data_dir)
    print("Files:", sorted(os.listdir(data_dir)))


def load_raw(data_dir="data"):
    """Read every competition CSV into a dict of DataFrames."""
    def read(name, **kwargs):
        return pd.read_csv(os.path.join(data_dir, name), **kwargs)

    return {
        "train": read("sales_train.csv", parse_dates=["date"]),
        "test": read("sales_test.csv", parse_dates=["date"]),
        "inventory": read("inventory.csv"),
        "calendar": read("calendar.csv", parse_dates=["date"]),
        "weights": read("test_weights.csv"),
    }


def clean_sales(df):
    """Basic cleaning shared by train and test.

    - drops train rows without a sales value
    - clips discounts to [0, 1] (the raw data contains a few negative values)
    - adds `max_discount`, the strongest of the seven discount types
    """
    df = df.copy()
    if "sales" in df.columns:
        df = df.dropna(subset=["sales"])
    present = [c for c in DISCOUNT_COLS if c in df.columns]
    df[present] = df[present].fillna(0).clip(0, 1)
    df["max_discount"] = df[present].max(axis=1)
    return df


def merge_all(sales, inventory, calendar, weights=None):
    """Join product info, calendar flags and evaluation weights onto sales rows."""
    df = sales.merge(inventory.drop(columns=["warehouse"], errors="ignore"),
                     on="unique_id", how="left")
    calendar = calendar.drop_duplicates(subset=["date", "warehouse"])
    df = df.merge(calendar, on=["date", "warehouse"], how="left")
    for col in CALENDAR_FLAGS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    if weights is not None:
        df = df.merge(weights, on="unique_id", how="left")
    return df


def add_date_features(df):
    """Calendar features derived from the date column."""
    df = df.copy()
    d = df["date"]
    df["year"] = d.dt.year
    df["month"] = d.dt.month
    df["day"] = d.dt.day
    df["dayofweek"] = d.dt.dayofweek
    df["dayofyear"] = d.dt.dayofyear
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    return df


def prepare(raw):
    """Run the full preprocessing pipeline and return (train, test) frames."""
    train = clean_sales(raw["train"])
    test = clean_sales(raw["test"])
    train = add_date_features(merge_all(train, raw["inventory"], raw["calendar"], raw["weights"]))
    test = add_date_features(merge_all(test, raw["inventory"], raw["calendar"], raw["weights"]))
    return train, test


def time_split(df, horizon_days=14):
    """Hold out the last `horizon_days` of train as validation.

    The Kaggle test set covers the 14 days right after train ends, so the
    validation set mimics that setup.
    """
    cutoff = df["date"].max() - pd.Timedelta(days=horizon_days)
    return df[df["date"] <= cutoff].copy(), df[df["date"] > cutoff].copy()


def make_id(df):
    """Build the submission id: `{unique_id}_{YYYY-MM-DD}`."""
    return df["unique_id"].astype(str) + "_" + df["date"].dt.strftime("%Y-%m-%d")


def reduce_memory(df):
    """Downcast numeric columns to save RAM (train has ~4M rows)."""
    for col in df.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")
        else:
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


# ---------------------------------------------------------------------------
# Assignment 2: history and interaction features
# ---------------------------------------------------------------------------

HISTORY_LAGS = (14, 21, 28, 35)
ROLLING_WINDOWS = (7, 28)
MIN_SHIFT = 14  # the test horizon is 14 days, so nothing newer than this is used
HISTORY_COLS = ([f"lag_{l}" for l in HISTORY_LAGS]
                + [f"roll_mean_{w}" for w in ROLLING_WINDOWS]
                + ["dow_mean_4w", "roll_ratio_7_28"])
INTERACTION_COLS = ["cat_x_dow", "wh_x_dow"]


def add_history_features(train, test, lags=HISTORY_LAGS, windows=ROLLING_WINDOWS,
                         min_shift=MIN_SHIFT):
    """Add lag and rolling-mean features of `sales` to train and test.

    Every feature for day d uses only sales from day d - min_shift or earlier.
    The test set covers the 14 days after train, so a test row never needs a
    sales value that is unknown at prediction time.

    The sales history is stored in a wide table (one row per calendar day, one
    column per item), so "14 days ago" means 14 calendar days even when an item
    has missing days.
    """
    hist = pd.concat([train[["unique_id", "date", "sales"]],
                      test[["unique_id", "date"]]], ignore_index=True)
    wide = hist.pivot_table(index="date", columns="unique_id", values="sales",
                            aggfunc="mean", dropna=False)
    days = pd.date_range(hist["date"].min(), hist["date"].max(), freq="D")
    wide = wide.reindex(days).astype("float32")

    tables = {f"lag_{l}": wide.shift(l) for l in lags}
    for w in windows:
        tables[f"roll_mean_{w}"] = wide.rolling(w, min_periods=1).mean().shift(min_shift)
    # lags 14, 21, 28 and 35 are all the same weekday as day d
    same_dow = np.stack([wide.shift(l).to_numpy() for l in (14, 21, 28, 35)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN at the start of a series
        tables["dow_mean_4w"] = pd.DataFrame(np.nanmean(same_dow, axis=0),
                                             index=wide.index, columns=wide.columns)

    row_of = pd.Series(np.arange(len(wide.index)), index=wide.index)
    col_of = pd.Series(np.arange(len(wide.columns)), index=wide.columns)

    def attach(df):
        df = df.copy()
        r = row_of.reindex(df["date"]).to_numpy()
        c = col_of.reindex(df["unique_id"]).to_numpy()
        for name, table in tables.items():
            df[name] = table.to_numpy()[r, c]
        # trend: recent level compared with the longer average
        df["roll_ratio_7_28"] = (df["roll_mean_7"] / (df["roll_mean_28"] + 1)).astype("float32")
        return df

    return attach(train), attach(test)


def add_interaction_features(train, test):
    """Category x weekday and warehouse x weekday codes for train and test.

    Assignment 1 showed that the weekly pattern differs by product category and
    by warehouse, so we give the model these combinations directly. The codes
    are built from both frames so that train and test use the same mapping.
    """
    cats = sorted(set(train["L1_category_name_en"]) | set(test["L1_category_name_en"]))
    whs = sorted(set(train["warehouse"]) | set(test["warehouse"]))

    def attach(df):
        df = df.copy()
        cat = pd.Categorical(df["L1_category_name_en"], categories=cats).codes
        wh = pd.Categorical(df["warehouse"], categories=whs).codes
        df["cat_x_dow"] = (cat * 7 + df["dayofweek"].to_numpy()).astype("int16")
        df["wh_x_dow"] = (wh * 7 + df["dayofweek"].to_numpy()).astype("int16")
        return df

    return attach(train), attach(test)


PRICE_COLS = ["price_ratio", "disc_price_ratio", "n_discount_types"]


def add_price_features(train, test):
    """Price and discount relative to the item's usual price.

    A 10-unit discount means something different for a cheap and an expensive
    item, so we compare each price with the item's median price. Prices are known
    in advance for the test days, so using them does not leak the target.
    """
    prices = pd.concat([train[["unique_id", "sell_price_main"]],
                        test[["unique_id", "sell_price_main"]]])
    usual = prices.groupby("unique_id")["sell_price_main"].median()

    def attach(df):
        df = df.copy()
        base = df["unique_id"].map(usual).replace(0, np.nan)
        df["price_ratio"] = (df["sell_price_main"] / base).astype("float32")
        paid = df["sell_price_main"] * (1 - df["max_discount"])
        df["disc_price_ratio"] = (paid / base).astype("float32")
        df["n_discount_types"] = (df[DISCOUNT_COLS] > 0).sum(axis=1).astype("int8")
        return df

    return attach(train), attach(test)
