"""``ArcticGenerator`` is SkyRL's gym generator on the Arctic client; only generation is Arctic's.

CPU only. ``skyrl.train.generators.skyrl_gym_generator`` (which needs torch and the rest of SkyRL) is replaced by a stub
base class that records its constructor arguments, so the test covers the adapter (``_ArcticEngineClient``) and how
``ArcticGenerator`` wires it in. Scoring is the base class's ``generate_batched`` and is not reimplemented here.
"""

import asyncio
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import pytest

ARCTIC_RL_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "integrations", "arctic_rl"))


@pytest.fixture(scope="module")
def generator():
    class SkyRLGymGenerator:
        def __init__(self, generator_cfg, skyrl_gym_cfg, inference_engine_client, tokenizer, policy_model_name=None):
            self.generator_cfg = generator_cfg
            self.skyrl_gym_cfg = skyrl_gym_cfg
            self.inference_engine_client = inference_engine_client
            self.tokenizer = tokenizer
            self.policy_model_name = policy_model_name

    names = ["skyrl", "skyrl.train", "skyrl.train.generators", "skyrl.train.generators.skyrl_gym_generator"]
    saved = {n: sys.modules.get(n) for n in names}
    for n in names:
        sys.modules[n] = types.ModuleType(n)
    sys.modules["skyrl.train.generators.skyrl_gym_generator"].SkyRLGymGenerator = SkyRLGymGenerator
    try:
        spec = importlib.util.spec_from_file_location("_arctic_generator", os.path.join(ARCTIC_RL_DIR, "generator.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for n in names:
            if saved[n] is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = saved[n]
    return module


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, conversation, add_generation_prompt=True, tokenize=True):
        assert tokenize
        return [ord(c) for c in "".join(m["content"] for m in conversation) + "<"]


class FakeClient:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    async def generate(self, prompts, sampling_params=None):
        self.calls.append((prompts, sampling_params))
        return self.outputs


def _cfg(batched=True, max_generate_length=4096):
    sampling = SimpleNamespace(temperature=0.7, top_p=0.9, max_generate_length=max_generate_length)
    return SimpleNamespace(batched=batched, sampling_params=sampling)


def _engine(generator, client, max_generate_length=4096):
    return generator._ArcticEngineClient(
        client, FakeTokenizer(), generator._fallback_sampling_params(_cfg(max_generate_length=max_generate_length))
    )


def _run(coro):
    return asyncio.run(coro)


def test_prompt_token_ids_go_to_the_server_unchanged_and_outputs_follow_skyrls_engine_shape(generator):
    client = FakeClient(
        [
            {"token_ids": [104, 105], "text": "hi", "finish_reason": "stop"},
            {"token_ids": [], "text": "ab", "finish_reason": "length"},
            {"token_ids": [120], "text": "", "finish_reason": "stop"},
            {"token_ids": [1], "text": "z", "finish_reason": "abort"},
            {"token_ids": [2], "text": "y", "finish_reason": None},
        ]
    )
    engine = _engine(generator, client)
    prompts = [[97, 98], [99], [1], [2], [3]]
    # The call SkyRL's generate_batched makes: engine_input first, the policy model name by keyword.
    out = _run(engine.generate({"prompt_token_ids": prompts, "sampling_params": {"max_tokens": 7}}, model="m"))
    assert client.calls == [(prompts, {"max_tokens": 7})]
    assert out["responses"] == ["hi", "ab", "x", "z", "y"]
    assert out["response_ids"] == [[104, 105], [97, 98], [120], [1], [2]]
    assert out["stop_reasons"] == ["stop", "length", "stop", "abort", "length"]
    for key in ("response_logprobs", "prompt_logprobs", "rollout_expert_indices", "rollout_sample_support"):
        assert out[key] is None


def test_conversation_prompts_are_tokenized_and_missing_sampling_params_come_from_the_config(generator):
    client = FakeClient([{"token_ids": [1], "text": "x", "finish_reason": "stop"}])
    engine = _engine(generator, client, max_generate_length=123)
    _run(engine.generate({"prompts": [[{"role": "user", "content": "q"}]], "sampling_params": {}}))
    assert client.calls[0][0] == [[ord("q"), ord("<")]]
    assert client.calls[0][1] == {"temperature": 0.7, "max_tokens": 123, "top_p": 0.9}


def test_a_result_count_that_does_not_match_the_prompts_is_an_error(generator):
    engine = _engine(generator, FakeClient([{"token_ids": [1], "text": "x", "finish_reason": "stop"}]))
    with pytest.raises(RuntimeError, match="1 results for 2 prompts"):
        _run(engine.generate({"prompt_token_ids": [[1], [2]], "sampling_params": None}))


def test_the_generator_is_skyrls_with_the_arctic_engine_client(generator):
    cfg, gym_cfg, client = _cfg(), object(), FakeClient([])
    gen = generator.ArcticGenerator(client, FakeTokenizer(), generator_cfg=cfg, skyrl_gym_cfg=gym_cfg)
    assert gen.generator_cfg is cfg and gen.skyrl_gym_cfg is gym_cfg
    assert isinstance(gen.inference_engine_client, generator._ArcticEngineClient)
    assert gen.inference_engine_client.arctic_client is client
    assert gen.inference_engine_client.default_sampling_params["max_tokens"] == 4096


def test_unbatched_generation_is_refused(generator):
    with pytest.raises(ValueError, match="batched"):
        generator.ArcticGenerator(FakeClient([]), FakeTokenizer(), generator_cfg=_cfg(batched=False), skyrl_gym_cfg=None)
