"""One place for the language-model call used by the CI scripts.

The key is read by the Anthropic SDK from the ANTHROPIC_API_KEY environment variable,
which the workflow fills from a repository secret. It is never printed or written to a
file. If the secret is not set, available() is False and every caller falls back to its
local (scikit-learn or rule-based) behaviour and says so in its output.
"""
import os

MODEL = os.environ.get("AI_MODEL") or "claude-opus-5-5"


def available():
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def ask(system, user, max_tokens=16000):
    """Return (text, note). text is None when the model was not used or declined."""
    if not available():
        return None, "No ANTHROPIC_API_KEY secret is configured, so the language model was not called."
    import anthropic

    client = anthropic.Anthropic(max_retries=2, timeout=300.0)
    request = dict(model=MODEL, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])
    try:
        try:
            # If the model declines a request, let the API retry it on its default fallback model.
            response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request)
        except (anthropic.BadRequestError, TypeError):
            response = client.messages.create(**request)
    except anthropic.AuthenticationError:
        return None, "The ANTHROPIC_API_KEY secret was rejected (invalid or revoked key)."
    except anthropic.RateLimitError:
        return None, "The language model is rate limited at the moment."
    except anthropic.APIStatusError as error:
        return None, f"The language model returned HTTP {error.status_code}."
    except anthropic.APIConnectionError:
        return None, "The language model could not be reached from the runner."
    if response.stop_reason == "refusal":
        return None, "The language model declined this request."
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    usage = response.usage
    note = f"Model {response.model}; {usage.input_tokens} input and {usage.output_tokens} output tokens."
    if response.stop_reason == "max_tokens":
        note += " The answer was cut off at the token limit."
    return text or None, note
