import pandas as pd
import io
from .preprocessing import compute_derived_features

BPH_RENAME = {
    "mass linker":                   "mass_linker",
    "mass Bph":                      "mass_bph",
    "volume co-modulator":           "volume_co_modulator",
    "volume linker solution":        "volume_linker_solution",
    "volume Zr6-oxocluster solution":"volume_zr6_solution",
    "temperature":                   "temperature",
    "time":                          "time_h",
    "success":                       "success",
    "reflection ratio 2.6:5.2":     "pxrd_ratio",
    "particle size":                 "particle_size_nm",
    "particle size distribution":    "particle_size_dist",
}

BA_RENAME = {
    "mass linker":                   "mass_linker",
    "mass BA":                       "mass_ba",
    "volume co-modulator":           "volume_co_modulator",
    "volume linker solution":        "volume_linker_solution",
    "volume Zr6-oxocluster solution":"volume_zr6_solution",
    "temperature":                   "temperature",
    "time":                          "time_h",
    "Hot Addition":                  "t_addition",
    "success":                       "success",
    "reflection ratio 2.6:5.2":     "pxrd_ratio",
    "particle size":                 "particle_size_nm",
    "particle size distribution":    "particle_size_dist",
}


def parse_csv(contents: bytes, mof_type: str) -> list[dict]:
    """
    Đọc CSV từ lab, rename cột, tính derived features.
    Trả về list of dicts sẵn sàng insert vào MongoDB.
    """
    df = pd.read_csv(io.BytesIO(contents))

    # Chọn rename map theo mof_type
    rename_map = BPH_RENAME if mof_type == "BPh" else BA_RENAME
    df = df.rename(columns=rename_map)

    # Thêm mof_type vào mỗi row
    df["mof_type"] = mof_type

    # Chỉ giữ các cột có trong rename map + mof_type
    keep_cols = list(rename_map.values()) + ["mof_type"]
    df = df[[c for c in keep_cols if c in df.columns]]

    # Thay NaN bằng None để MongoDB chấp nhận
    df = df.where(pd.notna(df), None)

    records = []
    for _, row in df.iterrows():
        data = row.to_dict()
        data = compute_derived_features(data)
        records.append(data)

    return records