from app.core.config import Settings, get_settings


def test_debug_uses_gateway_specific_environment_variable(monkeypatch):
    monkeypatch.setenv("DEBUG", "release")
    monkeypatch.delenv("GATEWAY_DEBUG", raising=False)
    assert Settings(_env_file=None).DEBUG is False
    monkeypatch.setenv("GATEWAY_DEBUG", "true")
    assert Settings(_env_file=None).DEBUG is True


def test_settings_load():
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.PROJECT_NAME == "Semantic Caching Gateway"
    assert settings.SIMILARITY_THRESHOLD in (0.75, 0.85)
    assert settings.QDRANT_URL == "http://localhost:6333"
