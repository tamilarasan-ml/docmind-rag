import pytest


@pytest.fixture(autouse=True)
def disable_persistent_features_for_legacy_app_tests(
    request,
    monkeypatch,
):
    if request.module.__name__.endswith("test_app"):
        monkeypatch.setenv(
            "DOCMIND_ENABLE_PERSISTENT_DOCUMENTS",
            "false",
        )
        monkeypatch.setenv(
            "DOCMIND_ENABLE_DOCUMENT_GATEWAY",
            "false",
        )