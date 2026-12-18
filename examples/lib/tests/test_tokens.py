"""The pinned tokenizer and chat templates: counts agree with the rendered string, and thinking-off adds 4 tokens."""
import os

import pytest

from lib import tokens


def _loaded(model):
    try:
        return tokens.Tokens(model)
    except FileNotFoundError as error:
        pytest.skip(f"pinned files not in the cache: {error}")


def test_thinking_off_adds_four_tokens_to_the_0_6b_prompt():
    tk = _loaded("0.6b")
    messages = [{"role": "user", "content": "How many large dogs may a traveller bring?"}]
    assert tk.count_chat(messages, enable_thinking=False) - tk.count_chat(messages, enable_thinking=None) == 4


def test_rendered_chat_ends_at_the_assistant_turn():
    tk = _loaded("0.6b")
    text = tk.render([{"role": "user", "content": "hi"}])
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_special_tokens_in_text_are_read_as_special():
    tk = _loaded("4b")
    ids = tk.encode("<|im_start|>user\nhi<|im_end|>")
    assert ids[0] == tk.encode("<|im_start|>")[0] and len(ids) == 5


def test_count_is_the_length_of_the_encoding():
    tk = _loaded("4b")
    text = "Clause 1.4: a railcard is valid for one year."
    assert tk.count(text) == len(tk.encode(text))


def test_missing_file_is_an_error_not_a_download(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        tokens.hf_file("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "tokenizer_config.json")
