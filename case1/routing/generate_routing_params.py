import sys
import os
import pandas as pd

TUNING_DEFAULTS = {
    'ITER2': 10,
    'T_PENALTY': 0.1,
    'H_COST': 0.9,
    'DETOUR': 30,
    'NO_ROUTING': 500,
    'LAYER_DETOUR_LENGTH_1': 3, 'LAYER_DETOUR_RATIO_1': 0.5,
    'LAYER_DETOUR_LENGTH_2': 3, 'LAYER_DETOUR_RATIO_2': 1.0,
    'LAYER_DETOUR_LENGTH_3': 1, 'LAYER_DETOUR_RATIO_3': 0.5,
    'LAYER_DETOUR_LENGTH_4': 3, 'LAYER_DETOUR_RATIO_4': 1.0,
}


def load_existing_tuning(param_csv):
    if not os.path.exists(param_csv):
        return {}
    table = pd.read_csv(param_csv, encoding="cp949")
    existing = dict(zip(table['name'], table['value']))
    return {k: existing[k] for k in TUNING_DEFAULTS if k in existing}


def main():
    instance_name, origin_file, pkg_file, result_file, param_csv = sys.argv[1:6]

    tuning = dict(TUNING_DEFAULTS)
    tuning.update(load_existing_tuning(param_csv))

    rows = [
        ("Category", "name", "value", "description"),
        ("Name", "version", instance_name, "Version (matches placement stage instance name)"),
        ("", "origin_file_dir", origin_file, "base die bump file (generator-converted)"),
        ("", "pkg_candidate_file_dir", pkg_file, "PKG bump candidate file (generator-converted)"),
        ("", "result_file_dir", result_file, "placement stage output file"),
    ]
    for key, value in tuning.items():
        rows.append(("Iteration/A*", key, value, "routing tuning param (defaults in setting.py)"))

    with open(param_csv, "w", encoding="cp949", newline="") as f:
        for row in rows:
            f.write(",".join(str(v) for v in row) + "\n")


if __name__ == "__main__":
    main()
