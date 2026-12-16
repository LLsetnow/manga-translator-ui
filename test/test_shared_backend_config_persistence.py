import asyncio
import json

from manga_translator.mode import share as share_module
from manga_translator.mode.share import MangaShare


def _service(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text('{"keep": "desktop"}\n', encoding="utf-8")
    monkeypatch.setattr(share_module, "DESKTOP_CONFIG_PATH", config_path)
    monkeypatch.setattr(share_module, "_read_desktop_config", lambda: {"keep": "desktop"})
    monkeypatch.setattr(
        share_module,
        "_load_desktop_config",
        lambda raw: ({"validated": True}, {"translator": raw}, {"save": True}),
    )
    monkeypatch.setattr(share_module, "MangaTranslator", lambda params: {"params": params})

    service = MangaShare.__new__(MangaShare)
    service.nonce = ""
    service.config_revision = share_module._config_revision({"before": True})
    service.progress_queue = asyncio.Queue()
    service._register_progress_hook = lambda: None
    return service, config_path


def test_session_config_does_not_change_desktop_config(tmp_path, monkeypatch):
    service, config_path = _service(tmp_path, monkeypatch)
    original = config_path.read_bytes()
    plugin_config = {"translator": {"target_lang": "JPN"}}

    changed = asyncio.run(service.apply_runtime_config(plugin_config, persist=False))

    assert changed is True
    assert config_path.read_bytes() == original
    assert service.config_document == plugin_config
    assert service.config_revision == share_module._config_revision(plugin_config)


def test_legacy_persistent_config_apply_still_writes_by_default(tmp_path, monkeypatch):
    service, config_path = _service(tmp_path, monkeypatch)
    plugin_config = {"translator": {"target_lang": "JPN"}}

    changed = asyncio.run(service.apply_runtime_config(plugin_config))

    assert changed is True
    assert json.loads(config_path.read_text(encoding="utf-8")) == plugin_config


def test_shared_profile_survives_legacy_client_without_exposing_key(tmp_path, monkeypatch):
    service, config_path = _service(tmp_path, monkeypatch)
    service._profile = {
        "model": "qwen-flash",
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "test-only-server-key",
        "cli": {"batch_size": 2},
    }
    cached = {
        "translator": {"user_api_base": "http://localhost:15004/v1", "user_api_model": "manga-qwen",
                       "user_api_key": "local", "target_lang": "CHS"},
        "cli": {"batch_size": 1},
    }
    assert asyncio.run(service.apply_runtime_config(cached))
    public = json.loads(config_path.read_text(encoding="utf-8"))
    assert public == service.config_document
    assert public["translator"]["user_api_model"] == "qwen-flash"
    assert public["translator"]["user_api_base"] == service._profile["api_base"]
    assert public["translator"]["target_lang"] == "CHS"
    assert public["translator"]["user_api_key"] is None
    assert public["cli"]["batch_size"] == 2
    assert "test-only-server-key" not in json.dumps(public)
    assert service.manga["params"]["translator"]["translator"]["user_api_key"] == "test-only-server-key"
    assert not asyncio.run(service.apply_runtime_config(cached, persist=False))
    assert cached["translator"]["user_api_key"] == "local"
