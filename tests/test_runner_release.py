import pytest

from bigdata2026.runner import run


def test_unimplemented_stage_is_not_silently_ignored(tmp_path):
    config = tmp_path / "invalid.yaml"
    config.write_text("name: invalid\ndataset: {}\ncandidate_gen: {}\n"
                      "learned_filter: {}\nllm_judge: {}\n")
    with pytest.raises(ValueError, match="does not execute a learned_filter"):
        run(config)
