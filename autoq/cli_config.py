import argparse
import json
from pathlib import Path
from typing import Any, Dict


try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency
    yaml = None


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a JSON config file. YAML is also supported when PyYAML is installed.",
    )


def parse_args_with_config(parser: argparse.ArgumentParser, section: str | None = None) -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=None)
    bootstrap_args, _ = bootstrap.parse_known_args()

    if bootstrap_args.config:
        config_defaults = load_cli_config(bootstrap_args.config, section=section)
        valid_dests = {action.dest for action in parser._actions}
        unknown_keys = sorted(key for key in config_defaults if key not in valid_dests)
        if unknown_keys:
            raise ValueError(
                f"Unknown config keys for section '{section or 'root'}': {', '.join(unknown_keys)}"
            )
        parser.set_defaults(**config_defaults)

    return parser.parse_args()


def load_cli_config(path: str | Path, section: str | None = None) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    raw_config = _read_config_file(config_path)
    if raw_config is None:
        return {}
    if not isinstance(raw_config, dict):
        raise ValueError(f"Config file must contain a top-level mapping: {config_path}")

    selected = _select_section(raw_config, section=section)
    flattened = _flatten_mapping(selected)
    flattened["config"] = str(config_path)
    return flattened


def _read_config_file(path: Path) -> Dict[str, Any] | None:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")

    if suffix == ".json":
        return json.loads(text)
    if suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError(
                f"YAML config support requires PyYAML. Either install it or use a JSON config instead: {path}"
            )
        return yaml.safe_load(text)
    raise ValueError(f"Unsupported config format for {path}. Use .json, .yaml, or .yml.")


def _select_section(raw_config: Dict[str, Any], section: str | None) -> Dict[str, Any]:
    if section is None or section not in raw_config:
        return raw_config

    shared = raw_config.get("shared", {})
    scoped = raw_config.get(section, {})
    if shared and not isinstance(shared, dict):
        raise ValueError("The 'shared' section in the config file must be a mapping.")
    if not isinstance(scoped, dict):
        raise ValueError(f"The '{section}' section in the config file must be a mapping.")

    return _deep_merge_dicts(shared or {}, scoped)


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _flatten_mapping(data: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}
    for raw_key, value in data.items():
        key = str(raw_key).replace("-", "_").strip()
        flat_key = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_mapping(value, prefix=flat_key))
        else:
            flattened[flat_key] = value
    return flattened
