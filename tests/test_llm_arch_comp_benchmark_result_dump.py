import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stgem.features import PiecewiseConstantSignal, Real, Signal, SignalRepresentation
from stgem.monitor.stl import as_robustness_monitor


def dynamic_import_models():
    package_name = "models"
    repo_root = Path(__file__).resolve().parents[1]
    package_dir = repo_root / package_name

    if not package_dir.exists():
        raise RuntimeError(
            "Please clone the arch-comp repository in the root folder from "
            "git@gitlab.abo.fi:aidoart/problems/archcomp24models.git and rename "
            "the folder to models"
        )

    config_path = package_dir / "config.py"
    if not config_path.exists():
        raise RuntimeError("models/config.py was not found; verify the repository checkout")

    module_name = f"{package_name}.config"

    if module_name in sys.modules:
        config_module = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, config_path)
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Unable to load module specification for {module_name} at {config_path}"
            )
        config_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = config_module
        spec.loader.exec_module(config_module)

    get_requirement = getattr(config_module, "get_requirement")
    get_sut = getattr(config_module, "get_sut")
    benchmarks = getattr(config_module, "benchmarks")
    requirements = getattr(config_module, "requirements")

    return get_requirement, get_sut, benchmarks, requirements


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _serialize_feature_vector(fv):
    if fv is None:
        return []

    feature_series = []
    for name in fv.names:
        feature = fv.feature(name)
        value = fv[name]
        if isinstance(feature, Signal):
            timestamps = value[0, :] if hasattr(value, "__getitem__") else value[0]
            samples = value[1, :] if hasattr(value, "__getitem__") else value[1]
        elif isinstance(feature, SignalRepresentation):
            timestamps, samples = feature.synthesize_signal()
        elif np.isscalar(value):
            timestamps = None
            samples = np.asarray([value])
        else:
            raise TypeError(f"Unsupported feature type for raw trace: {type(feature)!r}")

        if timestamps is not None:
            timestamps = np.asarray(timestamps, dtype=float)
        samples = np.asarray(samples)
        feature_series.append((name, timestamps, samples))

    reference_timestamps = next(
        (timestamps for _, timestamps, _ in feature_series if timestamps is not None),
        np.asarray([0.0]),
    )
    columns = [reference_timestamps]
    for name, timestamps, samples in feature_series:
        if timestamps is None:
            columns.append(np.repeat(samples[0], len(reference_timestamps)))
            continue
        if len(timestamps) != len(reference_timestamps) or not np.allclose(
            timestamps, reference_timestamps
        ):
            raise ValueError(
                f"Feature '{name}' does not share the feature vector timestamps"
            )
        if len(samples) != len(reference_timestamps):
            raise ValueError(
                f"Feature '{name}' has {len(samples)} values for "
                f"{len(reference_timestamps)} timestamps"
            )
        columns.append(samples)

    return np.column_stack(columns).tolist()


def _control_points_by_input_feature(sut):
    control_points = []
    for feature in sut.new_ifv():
        if isinstance(feature, (PiecewiseConstantSignal, SignalRepresentation)):
            control_points.append(
                int(getattr(feature, "_N_control_points", feature.dimension))
            )
        elif isinstance(feature, Real):
            control_points.append(1)
        else:
            control_points.append(int(getattr(feature, "dimension", 1)))
    return control_points


def _input_fv_from_row(sut, raw_input):
    if isinstance(raw_input, str):
        raw_input = ast.literal_eval(raw_input)

    if not isinstance(raw_input, dict):
        raise TypeError(f"Unsupported input payload type: {type(raw_input)!r}")

    input_fv = sut.new_ifv()
    values = []
    for name in input_fv.names:
        if name not in raw_input:
            raise KeyError(f"Missing input field '{name}' in result row")
        value = raw_input[name]
        feature = input_fv.feature(name)
        if isinstance(feature, Real) and isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != 1:
                raise ValueError(f"Scalar input field '{name}' must contain exactly one value")
            value = value[0]
        values.append(value)
    input_fv.set(values)
    return input_fv


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _enrich_result_rows(results, sut, formula, monitor, *, recompute_robustness=True):
    control_points = _control_points_by_input_feature(sut)
    enriched_rows = []

    for _, row in results.iterrows():
        record = row.to_dict()
        input_fv = _input_fv_from_row(sut, row["input"])

        record["raw_input"] = json.dumps(
            _serialize_feature_vector(input_fv),
            default=_json_default,
        )

        needs_robustness = recompute_robustness or _is_missing(
            record.get("raw_robustness")
        )
        output_fv, _ = sut.execute_test_fv(input_fv)

        if needs_robustness:
            raw_robustness = monitor(input_fv | output_fv, scale=False)
            record["raw_robustness"] = float(raw_robustness)
        record["raw_output"] = json.dumps(
            _serialize_feature_vector(output_fv),
            default=_json_default,
        )
        if _is_missing(record.get("raw_formula")):
            record["raw_formula"] = str(formula)
        record["control_points"] = json.dumps(control_points)
        enriched_rows.append(record)

    return pd.DataFrame(enriched_rows)


def _load_source_rows(path):
    df = pd.read_csv(path)
    required = {"system", "property", "input", "robustness"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Source CSV is missing required columns: {sorted(missing)}")

    for column in ("raw_input", "raw_output", "raw_formula", "control_points"):
        if column not in df:
            df[column] = None
        df[column] = df[column].astype(object)
    if "raw_robustness" not in df:
        df["raw_robustness"] = np.nan
    return df


def _write_results(results, path):
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    results.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def _benchmark_cache_entry(get_requirement, get_sut, benchmark, requirement):
    formulas, strict_horizon_check, sampling_period, mode = get_requirement(
        benchmark, requirement
    )
    sut = get_sut(benchmark, mode)
    monitor = as_robustness_monitor(
        formulas[0],
        input_fv=sut.new_ifv(),
        sampling_period=sampling_period,
        scale=False,
        strict_horizon_check=strict_horizon_check,
    )
    return {
        "sut": sut,
        "formula": formulas[0],
        "monitor": monitor,
    }


def test_arch_comp_sota_result_dump():
    source_path = (
        Path(__file__).resolve().parent
        / "ARCHCOMP_RESULTS"
        / "reformatted_last_history_rows.csv"
    )
    results = _load_source_rows(source_path)

    get_requirement, get_sut, _, _ = dynamic_import_models()

    for (system, requirement), group in results.groupby(
        ["system", "property"], sort=False
    ):
        entry = _benchmark_cache_entry(
            get_requirement, get_sut, system, requirement
        )
        try:
            for row_index in group.index:
                print(
                    f"Dumping row {row_index}: {system}/{requirement}",
                    flush=True,
                )
                try:
                    enriched = _enrich_result_rows(
                        results.loc[[row_index]],
                        entry["sut"],
                        entry["formula"],
                        entry["monitor"],
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to dump row {row_index} for {system}/{requirement}"
                    ) from exc
                for column, value in enriched.iloc[0].items():
                    results.at[row_index, column] = value
                _write_results(results, source_path)
        finally:
            entry["sut"].close()
