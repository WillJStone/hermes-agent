"""Tests for OpenRouter provider routing wiring from config."""

import os
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import yaml

from hermes_cli.config import DEFAULT_CONFIG, load_config, save_config, resolve_provider_routing


class TestProviderRoutingDefaults:
    """provider_routing exists in DEFAULT_CONFIG with correct shape."""

    def test_key_exists(self):
        assert "provider_routing" in DEFAULT_CONFIG

    def test_default_is_empty_dict(self):
        assert DEFAULT_CONFIG["provider_routing"] == {}

    def test_loaded_config_has_defaults(self, tmp_path):
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
            assert config["provider_routing"] == {}


class TestProviderRoutingConfigRoundtrip:
    """User values survive save -> load."""

    def test_per_model_roundtrip(self, tmp_path):
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
            config["provider_routing"] = {
                "moonshotai/kimi-k2": {"only": ["Fireworks"]},
                "default": {"sort": "price"},
            }
            save_config(config)

            reloaded = load_config()
            assert reloaded["provider_routing"]["moonshotai/kimi-k2"] == {"only": ["Fireworks"]}
            assert reloaded["provider_routing"]["default"] == {"sort": "price"}


class TestResolveProviderRouting:
    """resolve_provider_routing picks per-model, then default, then {}."""

    def test_exact_model_match(self):
        routing = {
            "moonshotai/kimi-k2": {"only": ["Fireworks"]},
            "default": {"sort": "price"},
        }
        result = resolve_provider_routing("moonshotai/kimi-k2", routing)
        assert result == {"only": ["Fireworks"]}

    def test_default_fallback(self):
        routing = {
            "moonshotai/kimi-k2": {"only": ["Fireworks"]},
            "default": {"sort": "price"},
        }
        result = resolve_provider_routing("anthropic/claude-sonnet-4.6", routing)
        assert result == {"sort": "price"}

    def test_no_match_no_default(self):
        routing = {
            "moonshotai/kimi-k2": {"only": ["Fireworks"]},
        }
        result = resolve_provider_routing("anthropic/claude-sonnet-4.6", routing)
        assert result == {}

    def test_empty_routing(self):
        assert resolve_provider_routing("any/model", {}) == {}

    def test_none_routing(self):
        assert resolve_provider_routing("any/model", None) == {}

    def test_non_dict_routing(self):
        assert resolve_provider_routing("any/model", "bad") == {}

    def test_non_dict_entry_ignored(self):
        routing = {"some/model": "not-a-dict"}
        assert resolve_provider_routing("some/model", routing) == {}


class TestAIAgentProviderRouting:
    """AIAgent stores provider routing params from constructor."""

    def test_params_stored(self):
        from run_agent import AIAgent

        with (
            patch("run_agent.get_tool_definitions", return_value=[]),
            patch("run_agent.check_toolset_requirements", return_value={}),
            patch("run_agent.OpenAI"),
        ):
            agent = AIAgent(
                api_key="test-key-1234567890",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                providers_allowed=["Fireworks"],
                providers_ignored=["DeepInfra"],
                providers_order=["Fireworks", "Together"],
                provider_sort="price",
            )
            assert agent.providers_allowed == ["Fireworks"]
            assert agent.providers_ignored == ["DeepInfra"]
            assert agent.providers_order == ["Fireworks", "Together"]
            assert agent.provider_sort == "price"

    def test_none_by_default(self):
        from run_agent import AIAgent

        with (
            patch("run_agent.get_tool_definitions", return_value=[]),
            patch("run_agent.check_toolset_requirements", return_value={}),
            patch("run_agent.OpenAI"),
        ):
            agent = AIAgent(
                api_key="test-key-1234567890",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert agent.providers_allowed is None
            assert agent.providers_ignored is None
            assert agent.providers_order is None
            assert agent.provider_sort is None


class TestGatewayProviderRouting:
    """GatewayRunner._load_provider_routing reads config.yaml correctly."""

    def test_loads_from_config(self, tmp_path):
        from gateway.run import GatewayRunner

        cfg = {"provider_routing": {"moonshotai/kimi-k2": {"only": ["Fireworks"]}, "default": {"sort": "latency"}}}
        cfg_path = tmp_path / "config.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)

        with patch("gateway.run._hermes_home", tmp_path):
            result = GatewayRunner._load_provider_routing()
        assert result == {"moonshotai/kimi-k2": {"only": ["Fireworks"]}, "default": {"sort": "latency"}}

    def test_returns_empty_when_missing(self, tmp_path):
        from gateway.run import GatewayRunner

        with patch("gateway.run._hermes_home", tmp_path):
            result = GatewayRunner._load_provider_routing()
        assert result == {}

    def test_returns_empty_on_no_key(self, tmp_path):
        from gateway.run import GatewayRunner

        cfg_path = tmp_path / "config.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump({"model": "test/model"}, f)

        with patch("gateway.run._hermes_home", tmp_path):
            result = GatewayRunner._load_provider_routing()
        assert result == {}
