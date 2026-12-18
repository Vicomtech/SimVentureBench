"""Single source of truth for building LLM clients.

Every Agno model and raw SDK client the benchmark uses is built here, for three
providers: LM Studio (the local server of record, or any OpenAI-compatible server at
``LMSTUDIO_BASE_URL``), OpenRouter and Anthropic.

Three things this module is deliberate about:

**One logical model, several provider ids.** :data:`MODEL_REGISTRY` maps a logical
name to a per-provider id, which is what makes ``PROVIDER = "openrouter"`` genuinely
a single-constant switch rather than a coordinated edit.

**The switch is asymmetric and fails loudly.** ``build_model("lmstudio", "claude-haiku-4.5")``
raises. A silent fallback to a different model would quietly invalidate an entire
run's provenance.

**Routing is pinned.** OpenRouter load-balances one model id across upstream
providers that differ in quantization and sampling, and ``temperature=0`` does not
make that deterministic. :func:`openrouter_extra_body` pins
``allow_fallbacks: false`` and requests per-call usage accounting so the served
upstream and the measured cost can be recorded per run.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from simventurebench.protocol.config import MODEL as RECORD_MODEL
from simventurebench.protocol.config import PROVIDER as RECORD_PROVIDER

#: Providers this module can build for.
PROVIDERS: tuple[str, ...] = ("lmstudio", "openrouter", "anthropic")

#: Providers that run on the local machine -- used to key worker counts
#: (4 hosted, 1 local) and to scope the paper's edge-feasibility claims.
LOCAL_PROVIDERS: frozenset[str] = frozenset({"lmstudio"})

#: ``reasoning_effort`` sent on LM Studio when ``think=False``, unless a model
#: overrides it (:attr:`ModelSpec.think_off_effort`). ``"none"`` is what
#: ministral (a verified byte-identical no-op) and qwen3.5-9b need: without it
#: qwen spent its whole output budget on hidden reasoning and returned
#: ``content == ''`` (2026-08-24: 195 output tokens, 0 characters of content,
#: 7-19 s/call; with it, 0.65 s, 11 tokens, valid JSON).
DEFAULT_THINK_OFF_EFFORT: str = "none"


@dataclass(frozen=True)
class ModelSpec:
    """One logical model and its id under each provider that serves it.

    ``think_off_effort`` is the ``reasoning_effort`` that switches this model's
    reasoning off on LM Studio. It is per model because the right value is: the
    same ``"none"`` that rescues qwen3.5-9b makes gemma-4-e2b reason for 7,874
    tokens and return empty content (found preparing the model ladder, 2026-09-24). The failure is silent --
    no error, no failed call, just an empty reply -- so a new model must be
    probed for the value it needs before it carries an arm.
    """

    logical_name: str
    ids: dict[str, str]
    think_off_effort: str = DEFAULT_THINK_OFF_EFFORT

    def id_for(self, provider: str) -> str:
        """Return the provider-specific model id.

        Args:
            provider: One of :data:`PROVIDERS`.

        Returns:
            The id to pass to that provider's client.

        Raises:
            ValueError: If this model is not served by that provider.
        """
        if provider not in self.ids:
            raise ValueError(
                f"model {self.logical_name!r} is not served by provider {provider!r}; "
                f"available: {sorted(self.ids)}"
            )
        return self.ids[provider]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # The study's default edge model. NOTE: the local and hosted artifacts are
    # NOT the same thing (~Q4_K_M vs the provider's build) -- the local-versus-hosted
    # agreement check exists to measure whether they agree before any hosted production run.
    "ministral-8b": ModelSpec("ministral-8b", {
        # Quantization is PINNED into the id. LM Studio JIT-loads on demand and,
        # with several variants downloaded, the bare id silently picks one --
        # producing a run whose quantization is unrecoverable from any logged
        # column, even though it is part of the reproducibility six-tuple.
        "lmstudio": "ministral-3-8b-instruct-2512@q4_k_m",
        "openrouter": "mistralai/ministral-8b-2512",
    }),
    # Second model of the reflection ablation: open-weight, non-Mistral, ~8B.
    "qwen3.5-9b": ModelSpec("qwen3.5-9b", {
        # GGUF Q4_K_M, pinned by variant: same engine and quantisation as
        # ministral. The MLX 4-bit variant (`qwen/qwen3.5-9b`, LM Studio's default
        # pick) ignores the json_schema response format -- it wrote no lessons in
        # a speed test before the reflection ablation. Still emits hidden reasoning
        # unless suppressed -- see DEFAULT_THINK_OFF_EFFORT above.
        "lmstudio": "qwen/qwen3.5-9b@q4_k_m",
        "openrouter": "qwen/qwen3.5-9b",
    }),
    # A hosted model for LLM-Rules (its frontier reference in development; the release holds no
    # run of it): temperature 0 and no thinking by default, the local arm's protocol. Dated
    # snapshot; retires "not sooner than 2026-10-15".
    "claude-haiku-4.5": ModelSpec("claude-haiku-4.5", {
        "anthropic": "claude-haiku-4-5-20251001", "openrouter": "anthropic/claude-haiku-4.5",
    }),
}

#: LM Studio's OpenAI-compatible endpoint (its own default), shared by the raw-SDK
#: path and the Agno path so the two cannot drift apart. Set LMSTUDIO_BASE_URL to use
#: another OpenAI-compatible server, e.g. llama.cpp's on the same GGUF file.
LMSTUDIO_BASE_URL: str = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")

#: Environment variable holding each hosted provider's key.
_API_KEY_ENV: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def think_off_effort(provider: str, model: str) -> str:
    """The ``reasoning_effort`` that switches ``model``'s reasoning off.

    Matches the logical name or the provider id, because runners hand
    :func:`build_model` either: the Loop runner resolves the id first and
    passes ``google/gemma-4-e2b@q4_k_m``, not ``gemma4-e2b``. An unregistered id
    gets :data:`DEFAULT_THINK_OFF_EFFORT`, as every model did before.

    Args:
        provider: One of :data:`PROVIDERS`.
        model: Logical name or provider id.

    Returns:
        The value to send as ``reasoning_effort``.
    """
    for spec in MODEL_REGISTRY.values():
        if model == spec.logical_name or model == spec.ids.get(provider):
            return spec.think_off_effort
    return DEFAULT_THINK_OFF_EFFORT


def resolve_model_id(provider: str, model: str) -> str:
    """Resolve a logical model name to a provider-specific id.

    A name absent from :data:`MODEL_REGISTRY` is passed through unchanged, so
    one-off ids (the 15-model benchmark) still work without registry churn.

    Args:
        provider: One of :data:`PROVIDERS`.
        model: Logical name or a literal provider id.

    Returns:
        The provider-specific model id.

    Raises:
        ValueError: If the provider is unknown, or the registered model is not
            served by that provider.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {list(PROVIDERS)}")
    if model in MODEL_REGISTRY:
        return MODEL_REGISTRY[model].id_for(provider)
    return model


def require_api_key(provider: str) -> str:
    """Return the API key for a hosted provider, or raise with the variable name.

    Args:
        provider: A hosted provider.

    Returns:
        The API key.

    Raises:
        ValueError: If the provider needs no key.
        RuntimeError: If the key is not set, naming the variable and the
            ``.env`` file that normally supplies it.
    """
    if provider not in _API_KEY_ENV:
        raise ValueError(f"provider {provider!r} does not use an API key")
    env_var = _API_KEY_ENV[provider]
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(
            f"{env_var} is not set -- required for provider {provider!r}. "
            "It is normally loaded from .env via load_dotenv() (see .env.example)."
        )
    return key


def json_schema_response_format(schema_model: Any, *, strict: bool = True) -> dict[str, Any]:
    """Build a native ``json_schema`` response_format for a Pydantic model.

    Every OpenAI-compatible provider here takes it.

    🔴 LM Studio REJECTS ``json_object`` with HTTP 400 ("response_format.type
    must be 'json_schema' or 'text'"). Because callers wrap the request in a
    try/except that degrades to a safe default, that 400 does not surface as a
    failure: it surfaces as a full run in which the component silently never
    ran. This helper exists so the correct request is written once.

    Args:
        schema_model: A Pydantic ``BaseModel`` subclass.
        strict: Request strict schema adherence. Nested models with defaults
            may need this off on stricter endpoints.

    Returns:
        The ``response_format`` dict to pass to ``chat.completions.create``.
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_model.__name__,
            "schema": schema_model.model_json_schema(),
            "strict": strict,
        },
    }


def openrouter_extra_body(
    upstream_order: list[str] | None = None,
    allow_fallbacks: bool = False,
) -> dict[str, Any]:
    """Build the OpenRouter ``extra_body`` that pins routing and asks for cost.

    Args:
        upstream_order: Preferred upstream providers, most-preferred first. None
            leaves the choice to OpenRouter but still forbids fallbacks once made.
        allow_fallbacks: Leave False for any run whose numbers are reported --
            a fallback silently swaps the served artifact mid-run.

    Returns:
        A dict suitable for Agno's ``extra_body``.
    """
    routing: dict[str, Any] = {"allow_fallbacks": allow_fallbacks}
    if upstream_order:
        routing["order"] = list(upstream_order)
    # usage.include makes the response carry token counts and the actual charge,
    # replacing the hardcoded price table that pid_tuner.py used to estimate from.
    return {"provider": routing, "usage": {"include": True}}


def build_model(
    provider: str,
    model: str,
    *,
    temperature: float = 0.0,
    timeout: float = 60.0,
    think: bool = False,
    upstream_order: list[str] | None = None,
    **kwargs: Any,
) -> Any:
    """Build an Agno model for any supported provider.

    Args:
        provider: One of :data:`PROVIDERS`.
        model: Logical name from :data:`MODEL_REGISTRY`, or a literal id.
        temperature: Sampling temperature.
        timeout: Per-request timeout [s].
        think: Thinking mode. Honoured on LM Studio (``reasoning_effort``);
            ignored by providers that expose no switch. Leave False for every control arm -- a thinking model
            under a constrained grammar can spend its whole budget on hidden
            reasoning and return empty content.
        upstream_order: OpenRouter upstream preference; see
            :func:`openrouter_extra_body`.
        **kwargs: Passed through to the underlying Agno model class.

    Returns:
        A configured Agno model instance.

    Raises:
        ValueError: If the provider is unknown or does not serve the model.
        RuntimeError: If a hosted provider's API key is missing.
    """
    model_id = resolve_model_id(provider, model)

    if provider == "lmstudio":
        from agno.models.lmstudio import LMStudio

        # The key is unused;
        # LM Studio must have the model loaded (`lms load <id>`) or the first
        # call 404s rather than loading on demand.
        # think=False is only meaningful here if it is actually sent.
        reasoning: dict[str, Any] = (
            {} if think else {"reasoning_effort": think_off_effort(provider, model)})
        return LMStudio(
            id=model_id, base_url=LMSTUDIO_BASE_URL, temperature=temperature, timeout=timeout,
            **reasoning, **kwargs,
        )

    if provider == "openrouter":
        from agno.models.openrouter import OpenRouter

        return OpenRouter(
            id=model_id,
            api_key=require_api_key(provider),
            temperature=temperature,
            timeout=timeout,
            extra_body=openrouter_extra_body(upstream_order),
            **kwargs,
        )

    if provider == "anthropic":
        from agno.models.anthropic import Claude

        return Claude(
            id=model_id, api_key=require_api_key(provider),
            temperature=temperature, timeout=timeout, thinking=None, **kwargs,
        )

    raise ValueError(f"unknown provider {provider!r}; choose from {list(PROVIDERS)}")


def build_openai_compatible_client(provider: str, timeout: float = 60.0) -> Any:
    """Build a raw OpenAI-compatible SDK client.

    :mod:`simventurebench.llm.pid_tuner` uses the SDK directly for its structured-output path
    rather than going through Agno; this keeps that path but gives it the same
    provider switch and the same registry as everything else.

    Args:
        provider: ``"lmstudio"`` or ``"openrouter"``.
            Anthropic is not OpenAI-compatible -- use
            :func:`build_anthropic_client`.
        timeout: Per-request timeout [s].

    Returns:
        An ``openai.OpenAI`` instance pointed at the right endpoint.

    Raises:
        ValueError: If the provider has no OpenAI-compatible endpoint.
        RuntimeError: If a hosted provider's API key is missing.
    """
    from openai import OpenAI

    if provider == "lmstudio":
        return OpenAI(base_url=LMSTUDIO_BASE_URL, api_key="lm-studio", timeout=timeout)
    if provider == "openrouter":
        return OpenAI(base_url="https://openrouter.ai/api/v1",
                      api_key=require_api_key(provider), timeout=timeout)
    raise ValueError(
        f"provider {provider!r} has no OpenAI-compatible endpoint; "
        "use build_anthropic_client() for anthropic"
    )


def require_server(provider: str) -> None:
    """Stop before a run starts if the local server does not answer.

    Without this check every call of the run would fail, each counted as a failure, and the
    run would be saved as if it had happened. The check lists the served models, so it
    generates nothing. Hosted providers are not checked: a missing key raises when their
    model or client is built.

    Args:
        provider: One of :data:`PROVIDERS`; only the local one is checked.

    Raises:
        SystemExit: If nothing answers at :data:`LMSTUDIO_BASE_URL`.
    """
    if provider not in LOCAL_PROVIDERS:
        return
    from openai import APIConnectionError

    try:
        build_openai_compatible_client(provider).models.list()
    except APIConnectionError:
        raise SystemExit(f"no server at {LMSTUDIO_BASE_URL}: start LM Studio's with `lms server start`, "
                         "or point LMSTUDIO_BASE_URL at another (docs/llm-serving.md)") from None


def build_anthropic_client(timeout: float = 60.0) -> Any:
    """Build a raw Anthropic SDK client.

    Args:
        timeout: Per-request timeout [s].

    Returns:
        An ``anthropic.Anthropic`` instance.
    """
    import anthropic

    return anthropic.Anthropic(api_key=require_api_key("anthropic"), timeout=timeout)


def provider_tag(provider: str, model: str) -> str:
    """Stable ``provider/model-id`` label for the experiment tracker.

    ``lmstudio/ministral-3-8b-instruct-2512@q4_k_m`` and
    ``openrouter/mistralai/ministral-8b-2512`` are different artifacts and must never
    collide in one ``model_id`` column.

    Args:
        provider: One of :data:`PROVIDERS`.
        model: Logical name or literal id.

    Returns:
        The tracker label.
    """
    return f"{provider}/{resolve_model_id(provider, model)}"


def folder_safe(model: str) -> str:
    """A model id as a folder-name part: ``mistralai/ministral-8b`` -> ``mistralai-ministral-8b``."""
    return re.sub(r"[^\w.@-]+", "-", model)


def model_suffix(provider: str, model: str) -> str:
    """Folder suffix of a run on another provider or model than the runs of record; "" for theirs.

    It keeps such a run out of the run of record's folder, which the paper's tables read.
    """
    return (f"_{provider}" if provider != RECORD_PROVIDER else "") + \
        (f"_{folder_safe(model)}" if model != RECORD_MODEL else "")


def served_upstream(response: Any) -> str | None:
    """Extract the upstream provider OpenRouter actually served a call from.

    Recorded per run so a hosted result can be traced to the artifact that
    produced it. Returns None when the field is absent (any non-OpenRouter
    provider, or an older response shape).

    Args:
        response: A provider response or Agno run-response object.

    Returns:
        The upstream provider name, or None.
    """
    for obj in (response, getattr(response, "raw", None), getattr(response, "response", None)):
        if obj is None:
            continue
        value = getattr(obj, "provider", None)
        if isinstance(value, str) and value:
            return value
        if isinstance(obj, dict) and isinstance(obj.get("provider"), str):
            return obj["provider"]
    return None


def call_cost_usd(response: Any) -> float | None:
    """Extract the measured cost of one OpenRouter call in USD.

    The cost per day and arm is reported, so it is measured per call, not estimated from a
    price table.

    Args:
        response: A provider response or Agno run-response object.

    Returns:
        Cost in USD, or None when the provider did not report one.
    """
    for obj in (response, getattr(response, "raw", None), getattr(response, "response", None)):
        if obj is None:
            continue
        usage = obj.get("usage") if isinstance(obj, dict) else getattr(obj, "usage", None)
        if usage is None:
            continue
        cost = usage.get("cost") if isinstance(usage, dict) else getattr(usage, "cost", None)
        if isinstance(cost, (int, float)):
            return float(cost)
    return None
