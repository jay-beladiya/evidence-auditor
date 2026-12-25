"""Env override for LLM provider config (no network, no real keys)."""

import importlib
import os
import sys

import pytest

KEYS = ["LLM_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
        "LLM_BASE_URL", "AUDITOR_MODEL", "GENERATOR_MODEL"]


@pytest.fixture
def reload_config(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)

    def _reload(env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        sys.modules.pop("src.config", None)
        return importlib.import_module("src.config")

    yield _reload
    sys.modules.pop("src.config", None)


def test_gemini_defaults(reload_config):
    cfg = reload_config({})
    assert cfg.LLM_API_KEY == ""
    assert "generativelanguage.googleapis.com" in cfg.LLM_BASE_URL
    assert cfg.AUDITOR_MODEL == "gemini-3.1-flash-lite"
    assert cfg.GENERATOR_MODEL == "gemini-3.1-flash-lite"


def test_openrouter_override(reload_config):
    cfg = reload_config({
        "OPENROUTER_API_KEY": "test-or-key",
        "LLM_BASE_URL": "https://openrouter.ai/api/v1",
        "AUDITOR_MODEL": "deepseek/deepseek-v4.1-flash-1214",
        "GENERATOR_MODEL": "deepseek/deepseek-v4.1-flash-1214",
    })
    assert cfg.LLM_API_KEY == "test-or-key"
    assert cfg.LLM_BASE_URL == "https://openrouter.ai/api/v1"
    assert cfg.AUDITOR_MODEL == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg.GENERATOR_MODEL == "deepseek/deepseek-v4.1-flash-1214"


def test_key_precedence(reload_config):
    cfg = reload_config({
        "LLM_API_KEY": "llm-key",
        "GEMINI_API_KEY": "gemini-key",
        "OPENROUTER_API_KEY": "or-key",
    })
    assert cfg.LLM_API_KEY == "llm-key"


def test_gemini_key_fallback(reload_config):
    cfg = reload_config({
        "GEMINI_API_KEY": "gemini-key",
        "OPENROUTER_API_KEY": "or-key",
    })
    assert cfg.LLM_API_KEY == "gemini-key"
