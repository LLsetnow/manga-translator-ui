import _bootstrap  # noqa: F401

import asyncio
import json

import pytest

from manga_translator.translators.common import _OpenAIResponse
from manga_translator.translators.openai import OpenAITranslator, _numbered_translations


@pytest.mark.parametrize("base_url,model", [
    ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-flash"),
    ("https://api.deepseek.com", "deepseek-flash"),
])
def test_retry_only_missing_ids_and_restore_input_order(monkeypatch, base_url, model):
    translator = OpenAITranslator()
    translator.base_url = base_url
    translator.model = model
    translator._thinking_level = "off"
    translator._enable_streaming = False
    translator.attempts = 2
    translator._reset_global_attempt_count()
    calls = []

    async def send(**params):
        calls.append(params)
        items = [{"id": 3, "translation": "再见"}, {"id": 1, "translation": "你好"}]
        if len(calls) == 2:
            items = [{"id": 2, "translation": "谢谢"}]
        content = json.dumps({"translations": items})
        return _OpenAIResponse({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    monkeypatch.setattr(translator.client.chat.completions, "create", send)
    result = asyncio.run(translator._translate_batch(["Hello", "Thanks", "Goodbye"], "ENG", "CHS"))
    assert result == ["你好", "谢谢", "再见"]
    assert len(calls) == 2
    assert calls[0]["messages"][0] == calls[1]["messages"][0]
    assert calls[0]["response_format"] == {"type": "json_object"}
    if model == "deepseek-flash":
        assert calls[0]["thinking"] == {"type": "disabled"}
        assert "enable_thinking" not in calls[0]
    else:
        assert calls[0]["enable_thinking"] is False
        assert "thinking" not in calls[0]
    retry = calls[1]["messages"][-1]["content"]
    assert "Thanks" in retry and "Hello" not in retry and "Goodbye" not in retry


@pytest.mark.parametrize("ids", [[1, 1], [1, 3], [0], ["invalid"]])
def test_reject_ambiguous_ids(ids):
    payload = {"translations": [{"id": i, "translation": "译文"} for i in ids]}
    with pytest.raises(ValueError):
        _numbered_translations(json.dumps(payload), [1, 2])
