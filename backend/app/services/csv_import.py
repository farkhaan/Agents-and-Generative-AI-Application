import pandas as pd
import io
from .preprocessing import compute_derived_features

COLUMN_MAPPING_BPH = {
    "mass linker"                   : "mass_linker",        # mg
    "mass Bph"                      : "mass_bph",           # g
    "volume co-modulator "           : "volume_co_modulator",# µL (TFA)
    "volume linker solution"        : "volume_linker_solution",
    "volume Zr6-oxocluster solution": "volume_zr6_solution",
    "temperature"                   : "temperature",
    "time"                          : "reaction_time",
    "success"                       : "success",
    "reflection ratio 2.6:5.2"     : "pxrd_ratio",
    "particle size"                 : "particle_size_nm",
    "particle size distribution"    : "particle_size_dist",
}

COLUMN_MAPPING_BA = {
    "mass linker"                   : "mass_linker",
    "mass BA"                       : "mass_ba",
    "volume co-modulator "           : "volume_co_modulator",
    "volume linker solution"        : "volume_linker_solution",
    "volume Zr6-oxocluster solution": "volume_zr6_solution",
    "temperature"                   : "temperature",
    "time"                          : "reaction_time",
    "Hot Addition"                  : "t_addition",         # raw °C
    "success"                       : "success",
    "reflection ratio 2.6:5.2"     : "pxrd_ratio",
    "particle size"                 : "particle_size_nm",
    "particle size distribution"    : "particle_size_dist",
}


def parse_csv(contents: bytes, mof_type: str) -> list[dict]:
    df: pd.DataFrame = pd.read_csv(  # type: ignore
        io.StringIO(contents.decode("utf-8"))
    )
    # DEBUG
    print("=== CSV columns ===")
    print(list(df.columns))
    print("===================")

    mapping = COLUMN_MAPPING_BA if mof_type == "BA" else COLUMN_MAPPING_BPH
    df = df.rename(columns=mapping)
    df["mof_type"] = mof_type

    if "t_addition" not in df.columns:
        df["t_addition"] = 25.0     #

    if "addition_hot" not in df.columns:
        df["addition_hot"] = df["t_addition"].apply(
            lambda x: 1 if x is not None and x > 25.0 else 0
        )

    # NaN → None
    records = df.where(pd.notnull(df), None).to_dict("records")

    # Derived features for each row
    return [compute_derived_features(r) for r in records]