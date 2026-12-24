"""One thin function over two APIs. Switching provider is one setting: LLM_PROVIDER."""

from dataclasses import dataclass
from functools import lru_cache, partial

from defence_research import config

MAX_OUTPUT_TOKENS = 4000  # Claude: includes its thinking

# USD per million tokens (input, output), checked 2026-12-24:
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class LLMError(Exception):
    pass


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        """0 for a local model and for a model that is not in PRICES."""
        price_in, price_out = PRICES.get(config.LLM_MODEL, (0, 0))
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6


def complete(system: str, message: str, schema: dict | None = None, seed: int = 0) -> Completion:
    """schema: the answer must be JSON of this shape."""
    if config.LLM_PROVIDER == "anthropic":
        return _anthropic(system, message, schema)
    return _openai(system, message, schema, seed)


@lru_cache(maxsize=1)
def _anthropic_client():
    import anthropic

    return anthropic.Anthropic()


def _anthropic(system: str, message: str, schema: dict | None) -> Completion:
    import anthropic

    output = {"effort": "low"}
    if schema:
        output["format"] = {"type": "json_schema", "schema": schema}
    try:
        response = _anthropic_client().messages.create(
            model=config.LLM_MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[{"role": "user", "content": message}],
            output_config=output,
        )
    except anthropic.APIError as e:
        raise LLMError(f"Claude API: {e}") from e
    # A refusal or a cut-off is handled by the agent, so no fallback model is configured.
    if response.stop_reason != "end_turn":
        raise LLMError(f"the model stopped early ({response.stop_reason})")
    text = "".join(block.text for block in response.content if block.type == "text")
    return Completion(text, response.usage.input_tokens, response.usage.output_tokens)


@lru_cache(maxsize=1)
def _openai_client():
    import openai

    return openai.OpenAI(base_url=config.OPENAI_BASE_URL, api_key=config.OPENAI_API_KEY)


def _openai(system: str, message: str, schema: dict | None, seed: int) -> Completion:
    import openai

    create = partial(
        _openai_client().chat.completions.create,
        model=config.LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": message}],
    )
    if schema:
        shape = {"name": "answer", "schema": schema, "strict": True}
        create = partial(create, response_format={"type": "json_schema", "json_schema": shape})
    try:
        try:
            response = create(max_tokens=300, temperature=0.3, seed=seed)
        except openai.BadRequestError:  # some hosted models reject these settings
            response = create()
    except openai.OpenAIError as e:
        raise LLMError(f"{config.OPENAI_BASE_URL}: {e}") from e
    usage = response.usage
    return Completion(
        response.choices[0].message.content or "", usage.prompt_tokens, usage.completion_tokens
    )
