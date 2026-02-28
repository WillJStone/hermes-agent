"""Tests for OpenRouter provider routing wiring from config."""

import os
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import yaml

from hermes_cli.config import DEFAULT_CONFIG, load_config, save_config


class TestProviderRoutingDefaults:
    """provider_routing exists in DEFAULT_CONFIG with correct shape."""

    def test_key_exists(self):
        assert "provider_routing" in DEFAULT_CONFIG

    def test_default_structure(self):
        pr = DEFAULT_CONFIG["provider_routing"]
        assert pr == {"only": [], "ignore": [], "order": [], "sort": ""}

    def test_loaded_config_has_defaults(self, tmp_path):
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
            assert config["provider_routing"] == DEFAULT_CONFIG["provider_routing"]


class TestProviderRoutingConfigRoundtrip:
    """User values survive save → load."""

    def test_roundtrip(self, tmp_path):
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
            config["provider_routing"] = {
                "only": ["Fireworks"],
                "ignore": ["DeepInfra"],
                "order": ["Fireworks", "Together"],
                "sort": "price",
            }
            save_config(config)

            reloaded = load_config()
            assert reloaded["provider_routing"]["only"] == ["Fireworks"]
            assert reloaded["provider_routing"]["ignore"] == ["DeepInfra"]
            assert reloaded["provider_routing"]["order"] == ["Fireworks", "Together"]
            assert reloaded["provider_routing"]["sort"] == "price"

    def test_partial_override_merges_defaults(self, tmp_path):
        """User sets only 'ignore'; other keys come from defaults."""
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            user_cfg = {"provider_routing": {"ignore": ["DeepInfra"]}}
            cfg_path = tmp_path / "config.yaml"
            with open(cfg_path, "w") as f:
                yaml.dump(user_cfg, f)

            config = load_config()
            assert config["provider_routing"]["ignore"] == ["DeepInfra"]
            assert config["provider_routing"]["only"] == []
            assert config["provider_routing"]["sort"] == ""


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

        cfg = {"provider_routing": {"only": ["Fireworks"], "sort": "latency"}}
        cfg_path = tmp_path / "config.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)

        with patch("gateway.run._hermes_home", tmp_path):
            result = GatewayRunner._load_provider_routing()
        assert result == {"only": ["Fireworks"], "sort": "latency"}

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
