"""ArcticGenerator — SkyRL's own gym generator, with Arctic RL as the inference engine.

Rollout generation goes through ``ArcticRLClient.generate()`` (the Arctic inference server) instead of SkyRL's vLLM
engines. Everything else is SkyRL's: ``SkyRLGymGenerator.generate_batched`` builds each sample's environment, runs
``env.init`` / ``env.step`` / ``env.close`` on the ``max_env_workers`` thread pool, truncates responses, builds the loss
masks and collects the rollout metrics. Reward scoring therefore stays in the client framework and runs the same code as
native SkyRL; this class only adapts the Arctic client to the engine interface the generator calls.
"""

import logging
from typing import Any, Dict, List, Optional

from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator

logger = logging.getLogger(__name__)


def _fallback_sampling_params(generator_cfg) -> Dict[str, Any]:
    """Sampling parameters for a call that carries none: the generator config's own."""
    sampling = generator_cfg.sampling_params
    return {
        "temperature": sampling.temperature,
        "max_tokens": sampling.max_generate_length,
        "top_p": sampling.top_p,
    }


class _ArcticEngineClient:
    """The slice of ``InferenceEngineInterface`` that ``SkyRLGymGenerator.generate_batched`` uses, on the Arctic client.

    ``generate`` sends the prompt token ids SkyRL built (the ids the training row stores) to the Arctic server, which
    accepts token-id prompts and so does not tokenize them again, and returns SkyRL's ``InferenceEngineOutput`` fields:
    response text, response token ids and stop reasons.
    """

    def __init__(self, arctic_client, tokenizer, default_sampling_params: Dict[str, Any]):
        self.arctic_client = arctic_client
        self.tokenizer = tokenizer
        self.default_sampling_params = dict(default_sampling_params)

    def _prompt_token_ids(self, engine_input: Dict[str, Any]) -> List[List[int]]:
        token_ids = engine_input.get("prompt_token_ids")
        if token_ids is not None:
            return [list(ids) for ids in token_ids]
        ids = []
        for prompt in engine_input["prompts"]:
            if isinstance(prompt, list):
                ids.append(list(self.tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True)))
            else:
                ids.append(self.tokenizer.encode(str(prompt), add_special_tokens=False))
        return ids

    async def generate(self, engine_input: Dict[str, Any], model: Optional[str] = None) -> Dict[str, Any]:
        prompt_ids = self._prompt_token_ids(engine_input)
        sampling_params = engine_input.get("sampling_params") or self.default_sampling_params
        raw_outputs = await self.arctic_client.generate(prompts=prompt_ids, sampling_params=sampling_params)
        if len(raw_outputs) != len(prompt_ids):
            raise RuntimeError(f"Arctic generate returned {len(raw_outputs)} results for {len(prompt_ids)} prompts")
        responses: List[str] = []
        response_ids: List[List[int]] = []
        stop_reasons: List[str] = []
        for output in raw_outputs:
            token_ids = output.get("token_ids", [])
            text = output.get("text", "")
            if not token_ids and text:
                token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not text and token_ids:
                text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            responses.append(text)
            response_ids.append(token_ids)
            # vLLM's names: "stop" for a finished sequence, "length" for a truncated one; anything else (for example
            # "abort") is passed through.
            stop_reasons.append(output.get("finish_reason") or "length")
        return {
            "responses": responses,
            "response_ids": response_ids,
            "stop_reasons": stop_reasons,
            "response_logprobs": None,
            "prompt_logprobs": None,
            "rollout_expert_indices": None,
            "rollout_sample_support": None,
        }


class ArcticGenerator(SkyRLGymGenerator):
    """``SkyRLGymGenerator`` (batched mode) generating through the Arctic RL client."""

    def __init__(
        self,
        arctic_client,
        tokenizer,
        generator_cfg,
        skyrl_gym_cfg,
        policy_model_name: Optional[str] = None,
    ):
        if not generator_cfg.batched:
            raise ValueError(
                "ArcticGenerator generates through the Arctic client one batch at a time; set generator.batched=true"
            )
        super().__init__(
            generator_cfg=generator_cfg,
            skyrl_gym_cfg=skyrl_gym_cfg,
            inference_engine_client=_ArcticEngineClient(
                arctic_client, tokenizer, _fallback_sampling_params(generator_cfg)
            ),
            tokenizer=tokenizer,
            policy_model_name=policy_model_name,
        )
