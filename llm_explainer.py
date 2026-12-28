"""Configurable external LLM API integration for the AI Report Explainer.

Reads environment variables (loaded from .env via python-dotenv in app.py):
  AI_PROVIDER        : 'gemini', 'openai', or 'openai_compatible'
  AI_API_KEY         : API key (NEVER hardcode, log, or expose in frontend)
  AI_MODEL           : Model name (NEVER invented; must be explicitly configured)
  AI_API_BASE_URL    : Optional base URL (required for openai_compatible)
  AI_TIMEOUT_SECONDS : Optional timeout in seconds (default: 25)

For AI_PROVIDER=gemini, uses the official Google Gen AI Python SDK (google-genai).

Privacy guarantee:
  Only the minimum non-identifying prediction data is sent externally:
    - predicted class label
    - numeric confidence percentages for all three classes
    - whether Grad-CAM heatmap is available
    - model architecture name (e.g., DenseNet121)
  Patient names, Patient IDs, contact details, filenames, notes, and X-ray
  images are NEVER passed to or sent by this module.
"""

import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
MAX_TRANSIENT_RETRIES = 2
RETRY_BACKOFF_SECONDS = (0.7, 1.5)

SYSTEM_PROMPT = (
    "You are a friendly assistant explaining a chest X-ray AI screening result "
    "in very simple English that an ordinary person can easily understand.\n\n"
    "STRICT SAFETY RULES:\n"
    "- Never claim the result is a confirmed medical diagnosis.\n"
    "- Never recommend medicines, dosages, or treatments.\n"
    "- Never claim a confidence score is the real medical probability of having a disease. "
    "Explain clearly that it shows how strongly the AI matched its learned image patterns.\n"
    "- Never invent findings that are not in the provided output.\n"
    "- Never claim Grad-CAM proves a disease or medically confirmed abnormality.\n\n"
    "WRITING STYLE:\n"
    "- Use short, clear sentences in everyday English.\n"
    "- Avoid difficult medical terms; if you use one, explain it in plain words.\n"
    "- Do NOT write long paragraphs and do NOT repeat the same idea.\n"
    "- Keep the entire explanation short and easy to scan.\n"
    "- Use clean standard Markdown headings (###) and bullets (-). Never escape symbols with backslashes.\n\n"
    "EXACT REQUIRED STRUCTURE:\n"
    "### Prediction\n"
    "State the predicted class clearly in one short sentence.\n\n"
    "### Confidence Scores\n"
    "List all three class percentages as simple bullet points:\n"
    "- COVID: XX.XX%\n"
    "- NORMAL: XX.XX%\n"
    "- PNEUMONIA: XX.XX%\n\n"
    "### What This Means\n"
    "Explain the predicted class in 1–2 easy sentences, noting the score reflects pattern matching, not medical certainty.\n\n"
    "### Grad-CAM\n"
    "Explain what the highlighted areas show in 1–2 simple sentences (or state it is unavailable).\n\n"
    "### Simple Summary\n"
    "Maximum 2–3 short sentences reminding the reader this is an AI screening result, not a diagnosis, and to consult a doctor."
)


def _read_config():
    provider = (os.environ.get("AI_PROVIDER") or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if not provider:
        return None, "AI Report Explainer is unavailable because AI_PROVIDER is not configured in .env."

    if provider not in ("gemini", "openai", "openai_compatible"):
        return (
            None,
            f"AI Report Explainer is unavailable: unsupported AI_PROVIDER '{provider}'. "
            "Supported values are gemini, openai, or openai_compatible.",
        )

    api_key = (os.environ.get("AI_API_KEY") or os.environ.get("LLM_API_KEY") or "").strip()
    if not api_key:
        return None, "AI Report Explainer is unavailable because AI_API_KEY is not set in .env."

    model = (os.environ.get("AI_MODEL") or os.environ.get("LLM_MODEL") or "").strip()
    if not model:
        return None, "AI Report Explainer is unavailable because AI_MODEL is not set in .env."

    base_url = (
        os.environ.get("AI_API_BASE_URL")
        or os.environ.get("LLM_API_BASE_URL")
        or (DEFAULT_OPENAI_BASE_URL if provider == "openai" else "")
    ).strip().rstrip("/")
    if provider in ("openai", "openai_compatible") and not base_url:
        return (
            None,
            "AI Report Explainer is unavailable because AI_API_BASE_URL is required for openai_compatible.",
        )

    raw_timeout = os.environ.get("AI_TIMEOUT_SECONDS", "25")
    try:
        timeout = max(5, min(60, int(raw_timeout)))
    except ValueError:
        timeout = 25

    return {
        "provider": provider,
        "api_key": api_key,
        "model": model,
        "base_url": base_url,
        "timeout": timeout,
    }, None


def build_minimal_prompt(predicted_class, probs, class_labels, gradcam_available, model_name="DenseNet121"):
    """Construct a privacy-minimal prompt containing ONLY non-identifying model outputs."""
    score_lines = [
        f"- {label}: {float(probs[i]) * 100.0:.2f}%"
        for i, label in enumerate(class_labels)
    ]
    gradcam_text = (
        "Available (warm colors show regions with stronger influence on the prediction; "
        "cool colors show weaker influence)."
        if gradcam_available
        else "Not available for this analysis."
    )
    return (
        f"Predicted class: {predicted_class}\n"
        "Confidence scores:\n"
        + "\n".join(score_lines)
        + f"\nGrad-CAM heatmap: {gradcam_text}\n\n"
        "Please write the short, simple-English explanation using the exact 5 headings."
    )


def _scrub_secret(text, secret):
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _is_transient_error(exc):
    code = getattr(exc, "code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    msg = str(exc).upper()
    return any(tok in msg for tok in ("UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMED OUT", "TIMEOUT", "CONNECTION RESET"))


def _classify_gemini_error(exc):
    """Map Gemini SDK errors to safe user-facing messages (never leaking keys)."""
    msg = str(exc).upper()
    code = getattr(exc, "code", None)
    if code == 429 or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg:
        return "AI Report Explainer is temporarily unavailable because the Gemini API rate/quota limit (429) was reached. Please wait a moment and try again."
    if code in (401, 403) or "API_KEY_INVALID" in msg or "UNAUTHENTICATED" in msg or "PERMISSION_DENIED" in msg:
        return "AI Report Explainer is unavailable because the configured Gemini API key was rejected (401/403)."
    if code == 404 or "NOT_FOUND" in msg:
        return "AI Report Explainer is unavailable because the configured Gemini model was not found (404)."
    if code == 400 or "INVALID_ARGUMENT" in msg:
        return "AI Report Explainer could not be generated because the API request or AI_MODEL configuration is invalid (400)."
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)) or "TIMED OUT" in msg or "TIMEOUT" in msg or "CONNECT" in msg:
        return "AI Report Explainer is temporarily unavailable due to a network or timeout error. Please try again."
    if code in (500, 502, 503, 504) or "UNAVAILABLE" in msg:
        return "AI Report Explainer is temporarily unavailable due to a Gemini service error. Please try again shortly."
    return "AI Report Explainer could not be generated due to a Gemini API or network error. No explanation was invented."


def _call_gemini_sdk(cfg, user_prompt, system_prompt=SYSTEM_PROMPT, max_output_tokens=380):
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=cfg["api_key"],
        http_options=types.HttpOptions(timeout=cfg["timeout"] * 1000),
    )
    last_exc = None
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=cfg["model"],
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    max_output_tokens=max_output_tokens,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise ValueError("Gemini returned an empty explanation.")
            return text
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_TRANSIENT_RETRIES and _is_transient_error(exc):
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
                continue
            print(
                f"ERROR [llm_explainer/gemini]: {type(exc).__name__} "
                f"(code={getattr(exc, 'code', None)}): {_scrub_secret(str(exc), cfg['api_key'])[:200]}"
            )
            raise last_exc


def _post_json(url, payload, headers, timeout):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_openai_compatible(cfg, user_prompt, system_prompt=SYSTEM_PROMPT, max_tokens=380):
    endpoint = cfg["base_url"] if cfg["base_url"].endswith("/chat/completions") else f"{cfg['base_url']}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg['api_key']}",
    }
    payload = {
        "model": cfg["model"],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    body = _post_json(endpoint, payload, headers, cfg["timeout"])
    choices = body.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    if not text:
        raise ValueError("Provider returned an empty explanation.")
    return text


def generate_ai_explanation(predicted_class, probs, class_labels, gradcam_available, model_name="DenseNet121"):
    """Generate a simple-English explanation using the configured external LLM API.

    Returns UNAVAILABLE/ERROR honestly when unconfigured or failing instead of
    inventing a synthetic AI explanation.
    """
    cfg, cfg_error = _read_config()
    if cfg is None:
        return {"status": "UNAVAILABLE", "text": cfg_error, "provider": "", "model": ""}

    user_prompt = build_minimal_prompt(
        predicted_class, probs, class_labels, gradcam_available, model_name=model_name
    )

    try:
        if cfg["provider"] == "gemini":
            text = _call_gemini_sdk(cfg, user_prompt)
        else:
            text = _call_openai_compatible(cfg, user_prompt)
        return {
            "status": "GENERATED",
            "text": text,
            "provider": cfg["provider"],
            "model": cfg["model"],
        }
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            msg = "AI Report Explainer is temporarily unavailable because the API quota limit was reached."
        elif exc.code in (401, 403):
            msg = "AI Report Explainer is unavailable because the configured API key was rejected."
        else:
            msg = f"AI Report Explainer could not be generated (provider HTTP {exc.code})."
        return {"status": "ERROR", "text": msg, "provider": cfg["provider"], "model": cfg["model"]}
    except Exception as exc:
        msg = _classify_gemini_error(exc) if cfg["provider"] == "gemini" else (
            "AI Report Explainer could not be generated due to a temporary API or network error. "
            "No explanation was invented."
        )
        return {"status": "ERROR", "text": msg, "provider": cfg["provider"], "model": cfg["model"]}


SUPPORTED_EXPLANATION_LANGUAGES = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
}

TRANSLATION_SYSTEM_PROMPT = (
    "You are a careful medical-imaging translator for patients.\n"
    "Translate ONLY the provided English chest X-ray screening explanation into the requested language.\n\n"
    "STRICT RULES:\n"
    "- Use simple everyday words that ordinary patients can easily understand.\n"
    "- Preserve the exact original meaning.\n"
    "- Keep the exact same Markdown headings (###), short paragraphs, and bullet points (-).\n"
    "- Never escape Markdown symbols with backslashes.\n"
    "- Keep class labels (COVID, NORMAL, PNEUMONIA) and all percentage numbers EXACTLY unchanged.\n"
    "- Explain any difficult medical terms in simple words in the target language.\n"
    "- Do NOT add new medical findings, diagnoses, treatments, or recommendations.\n"
    "- Do NOT omit any section or safety reminder from the original text.\n"
    "- Output ONLY the translated explanation without extra preamble or commentary."
)


def translate_explanation(english_text, target_lang_code):
    """Translate an existing non-identifying English explanation into an allowed language.

    Does NOT alter or regenerate the original English explanation.
    Returns dict: {status: 'GENERATED'|'UNAVAILABLE'|'ERROR', text, language, language_name}.
    """
    lang = (target_lang_code or "").strip().lower()
    if lang not in SUPPORTED_EXPLANATION_LANGUAGES:
        return {
            "status": "ERROR",
            "text": "Unsupported language selected.",
            "language": lang,
            "language_name": "",
        }
    lang_name = SUPPORTED_EXPLANATION_LANGUAGES[lang]
    source_text = (english_text or "").strip()
    if not source_text:
        return {
            "status": "ERROR",
            "text": "No English explanation is available to translate.",
            "language": lang,
            "language_name": lang_name,
        }
    if lang == "en":
        return {
            "status": "GENERATED",
            "text": source_text,
            "language": "en",
            "language_name": lang_name,
        }

    cfg, cfg_error = _read_config()
    if cfg is None:
        return {
            "status": "UNAVAILABLE",
            "text": cfg_error.replace("AI Report Explainer", "Translation service"),
            "language": lang,
            "language_name": lang_name,
        }

    user_prompt = (
        f"Target language: {lang_name}\n\n"
        "English explanation to translate:\n"
        f"{source_text}"
    )

    try:
        if cfg["provider"] == "gemini":
            translated = _call_gemini_sdk(
                cfg,
                user_prompt,
                system_prompt=TRANSLATION_SYSTEM_PROMPT,
                max_output_tokens=700,
            )
        else:
            translated = _call_openai_compatible(
                cfg,
                user_prompt,
                system_prompt=TRANSLATION_SYSTEM_PROMPT,
                max_tokens=700,
            )
        return {
            "status": "GENERATED",
            "text": translated,
            "language": lang,
            "language_name": lang_name,
        }
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            msg = "Translation is temporarily unavailable because the API quota limit was reached. Please try again later."
        elif exc.code in (401, 403):
            msg = "Translation is unavailable because the configured API key was rejected."
        else:
            msg = f"Translation failed (provider HTTP {exc.code}). No translation was invented."
        return {"status": "ERROR", "text": msg, "language": lang, "language_name": lang_name}
    except Exception as exc:
        if cfg["provider"] == "gemini":
            msg = _classify_gemini_error(exc).replace("AI Report Explainer", "Translation")
        else:
            msg = "Translation could not be completed due to a temporary API or network error. Please try again."
        return {"status": "ERROR", "text": msg, "language": lang, "language_name": lang_name}
