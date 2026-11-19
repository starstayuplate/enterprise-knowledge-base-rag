import pytest

from app.config import LLMSettings


def test_settings_reports_all_missing_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    variable_names = (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
    )

    for name in variable_names:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError) as error:
        LLMSettings.from_env()

    message = str(error.value)

    assert "LLM_API_KEY" in message
    assert "LLM_BASE_URL" in message
    assert "LLM_MODEL" in message


def test_settings_reads_and_strips_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", " test-key ")
    monkeypatch.setenv("LLM_BASE_URL", " https://example.com ")
    monkeypatch.setenv("LLM_MODEL", " test-model ")
    settings = LLMSettings.from_env()
    assert settings.api_key == "test-key"
    assert settings.base_url == "https://example.com"
    assert settings.model == "test-model"
