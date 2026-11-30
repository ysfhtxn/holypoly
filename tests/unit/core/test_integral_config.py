"""Configuration validation stays in the Torch-free parent environment."""

import argparse

import pytest

from holypoly.core.config import ConfigError, load_config
from holypoly.models.length_head_config import (
    add_integral_head_arguments,
    resolve_integral_options,
)


def test_integral_yaml_and_cli_precedence(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "training:\n  head_type: tcn\n  length_head_mode: sum\n"
        "  length_head_type: gated_rate_integral\n  use_exit_bias: true\n"
        "  rate_beta: 0.1\n  s_local_clamp: [5, 50]\n"
    )
    config = load_config(path, environ={})
    assert config.training.length_head_type == "gated_rate_integral"
    assert config.training.s_local_clamp == (5.0, 50.0)
    parser = argparse.ArgumentParser()
    add_integral_head_arguments(parser)
    inherited = resolve_integral_options(parser.parse_args([]), config.training)
    assert inherited["use_exit_bias"] is True and inherited["rate_beta"] == 0.1
    explicit = resolve_integral_options(
        parser.parse_args(["--rate-beta", "0", "--no-use-exit-bias"]), config.training
    )
    assert explicit["rate_beta"] == 0 and explicit["use_exit_bias"] is False
    defaults = load_config(environ={}).training
    assert defaults.length_head_type == "sum_mean_duration"
    assert defaults.poly_stride == 6 and defaults.init_alpha == 0.83
    assert defaults.use_exit_bias is False


@pytest.mark.parametrize(
    "setting",
    [
        "length_head_type: unknown",
        "poly_stride: 0",
        "poly_stride: true",
        "rate_beta: -0.1",
        "rate_beta: 1",
        "init_alpha: .nan",
        "init_alpha: 0",
        "use_exit_bias: yesplease",
        "b_exit_max: -1",
        "s_local_clamp: [4]",
        "s_local_clamp: [0, 60]",
        "s_local_clamp: [60, 4]",
    ],
)
def test_invalid_integral_yaml_is_explicit(tmp_path, setting: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(f"training:\n  {setting}\n")
    with pytest.raises(ConfigError):
        load_config(path, environ={})
