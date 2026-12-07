import pytest
from pydantic import ValidationError

from branched_rag.config import get_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("VECTOR_STORE", "EMBEDDING_PROVIDER", "LLM_MODEL", "BRANCHES", "SELECT_MARGIN"):
        monkeypatch.delenv(var, raising=False)


def test_defaults_need_only_gemini_key():
    s = get_settings(_env_file=None)
    assert s.llm_model == "gemini-flash-latest"
    assert (s.branches, s.branch_top_k, s.select_margin, s.min_branch_score) == (3, 3, 0.2, 0.3)
    assert s.vector_store == "chroma" and s.embedding_provider == "huggingface"


@pytest.mark.parametrize("n", [0, 6])
def test_branches_bounded(n):
    with pytest.raises(ValidationError):
        get_settings(_env_file=None, branches=n)


def test_env_override(monkeypatch):
    monkeypatch.setenv("BRANCHES", "2")
    assert get_settings(_env_file=None).branches == 2
