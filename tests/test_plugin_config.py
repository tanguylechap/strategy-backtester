"""Tests for the plugin config YAML loader and exporter."""

import pytest
import os
import tempfile
import yaml

from quant_research.core.schema_types import ParamDef
from quant_research.config.plugin_config import (
    validate_against_schema,
    load_plugin_config,
    export_plugin_config,
    schema_to_yaml,
    write_plugin_config,
)
from quant_research.config.settings import load_composer_config, clear_config_cache


# ── Fixtures ──

@pytest.fixture
def int_schema():
    return [
        ParamDef(name="fast", dtype=int, default=10, min=1, max=100),
        ParamDef(name="slow", dtype=int, default=30, min=1, max=200),
    ]


@pytest.fixture
def mixed_schema():
    return [
        ParamDef(name="period", dtype=int, default=20, min=5, max=100),
        ParamDef(name="threshold", dtype=float, default=0.5, min=0.0, max=1.0),
        ParamDef(name="enabled", dtype=bool, default=False),
        ParamDef(name="label", dtype=str, default="test"),
    ]


# ── Tests for validate_against_schema ──

class TestValidateAgainstSchema:
    def test_int_params_validate(self, int_schema):
        params = {"fast": 5, "slow": 50}
        result = validate_against_schema(params, int_schema)
        assert result["fast"] == 5
        assert result["slow"] == 50

    def test_float_coercion(self, mixed_schema):
        params = {"period": 30, "threshold": "0.75", "enabled": True, "label": "my"}
        result = validate_against_schema(params, mixed_schema)
        assert result["period"] == 30
        assert result["threshold"] == 0.75
        assert result["enabled"] is True
        assert result["label"] == "my"

    def test_bool_coercion(self, mixed_schema):
        params = {"period": 20, "threshold": 0.5, "enabled": 1, "label": "x"}
        result = validate_against_schema(params, mixed_schema)
        assert result["enabled"] is True

    def test_list_coercion(self):
        schema = [ParamDef(name="tags", dtype=list, default=[])]
        params = {"tags": ["a", "b"]}
        result = validate_against_schema(params, schema)
        assert result["tags"] == ["a", "b"]

    def test_list_single_value(self):
        schema = [ParamDef(name="tags", dtype=list, default=[])]
        params = {"tags": "single"}
        result = validate_against_schema(params, schema)
        assert result["tags"] == ["single"]

    def test_min_check(self, int_schema):
        params = {"fast": 0, "slow": 30}
        with pytest.raises(ValueError, match="< min"):
            validate_against_schema(params, int_schema)

    def test_max_check(self, int_schema):
        params = {"fast": 5, "slow": 300}
        with pytest.raises(ValueError, match="> max"):
            validate_against_schema(params, int_schema)

    def test_unknown_param_skipped_in_non_strict(self, int_schema):
        params = {"fast": 5, "slow": 30, "unknown_param": 42}
        result = validate_against_schema(params, int_schema, strict=False)
        assert result["unknown_param"] == 42

    def test_unknown_param_raises_in_strict(self, int_schema):
        params = {"fast": 5, "slow": 30, "unknown_param": 42}
        with pytest.raises(ValueError, match="Unknown parameter"):
            validate_against_schema(params, int_schema, strict=True)

    def test_fills_missing_schema_defaults(self, mixed_schema):
        result = validate_against_schema({}, mixed_schema)
        assert result["period"] == 20
        assert result["threshold"] == 0.5
        assert result["enabled"] is False
        assert result["label"] == "test"

    def test_type_coercion_error(self, mixed_schema):
        params = {"period": "not_a_number", "threshold": 0.5}
        with pytest.raises(ValueError, match="cannot coerce"):
            validate_against_schema(params, mixed_schema)


class TestExportPluginConfig:
    def test_export_basic(self):
        yaml_str = export_plugin_config("test_strat", "Test Strategy",
                                        {"fast": 10, "slow": 30})
        assert "name: Test Strategy" in yaml_str
        assert "fast: 10" in yaml_str

    def test_export_filters_by_schema(self, int_schema):
        yaml_str = export_plugin_config("test", "Test", {
            "fast": 5, "slow": 50, "extra": 99,
        }, schema=int_schema)
        doc = yaml.safe_load(yaml_str)
        assert "extra" not in doc["params"]

    def test_export_no_schema_keeps_all(self):
        yaml_str = export_plugin_config("test", "Test", {
            "fast": 5, "slow": 50, "extra": 99,
        })
        doc = yaml.safe_load(yaml_str)
        assert doc["params"]["extra"] == 99

    def test_export_schema_remove_excluded_params(self, int_schema):
        yaml_str = export_plugin_config("test", "Test",
                                        {"fast": 5, "slow": 50, "extra": 99},
                                        schema=int_schema)
        doc = yaml.safe_load(yaml_str)
        assert "extra" not in doc["params"]


class TestSchemaToYaml:
    def test_schema_to_yaml_has_headers(self, int_schema):
        y = schema_to_yaml(int_schema)
        assert "# Parameter schema" in y
        assert "fast:" in y

    def test_schema_to_yaml_includes_defaults(self):
        s = [ParamDef(name="x", dtype=int, default=42)]
        y = schema_to_yaml(s)
        assert "x:" in y


class TestWritePluginConfig:
    def test_write_and_read_back(self):
        schema = [ParamDef(name="a", dtype=int, default=1)]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_plugin_config("test_plugin", {"a": 99},
                                       schema=schema, config_dir=tmpdir)
            assert os.path.exists(path)
            with open(path, "r") as f:
                content = yaml.safe_load(f)
            assert content["params"]["a"] == 99

    def test_write_creates_strategies_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_plugin_config("my_plugin", {"x": 1},
                                       config_dir=tmpdir)
            assert os.path.exists(path)
            assert os.path.dirname(path) == os.path.join(tmpdir, "strategies")


class TestLoadComposerConfig:
    def test_load_equal_weight_has_strategies(self):
        clear_config_cache()
        cfg = load_composer_config("equal_weight")
        assert "strategies" in cfg
        assert len(cfg["strategies"]) >= 2

    def test_load_equal_weight_has_composer(self):
        clear_config_cache()
        cfg = load_composer_config("equal_weight")
        assert cfg["composer"] == "equal_weight"

    def test_load_unknown_config_returns_empty(self):
        clear_config_cache()
        cfg = load_composer_config("nonexistent_composer")
        assert cfg == {}
