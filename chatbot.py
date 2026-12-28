"""Configurable external LLM chatbot helper for Patients and Approved Doctors.

Reads environment variables (loaded from .env via python-dotenv in app.py):
  AI_PROVIDER        : 'gemini', 'openai', or 'openai_compatible'
  AI_API_KEY         : API key (NEVER hardcode, log, or expose in frontend)
  AI_MODEL           : Model identifier (NEVER invented; must be explicitly set)
  AI_API_BASE_URL    : Optional base URL (required for openai_compatible)
  AI_TIMEOUT_SECONDS : Optional HTTP timeout in seconds (default: 25)

For AI_PROVIDER=gemini, uses the official Google Gen AI Python SDK (google-genai).

Privacy & Safety:
  - Never sends patient names, Patient IDs, emails, contact details, filenames,
    or X-ray/Grad-CAM images to the external API.
  - Only sends minimal non-identifying report numbers (predicted class, 3 scores,
    Grad-CAM availability) when the user explicitly attaches an authorized report.
  - Returns an honest UNAVAILABLE/ERROR message if not configured or if the API
    fails; never invents fake AI answers.
"""

import json
import os
import time
import urllib.error
import urllib.request

MAX_HISTORY_MESSAGES = 12
MAX_USER_MESSAGE_CHARS = 2000
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
MAX_TRANSIENT_RETRIES = 2
RETRY_BACKOFF_SECONDS = (0.7, 1.5)

CHAT_SYSTEM_PROMPT = (
    "You are a helpful chest X-ray assistant in a deep-learning academic project "
    "with three screening classes: COVID, NORMAL, and PNEUMONIA.\n\n"
    "STRICT SAFETY & PRIVACY RULES:\n"
    "- Never claim to diagnose a disease or confirm a medical condition. Always make clear "
    "that a model result is an AI prediction, not a confirmed diagnosis.\n"
    "- Never prescribe medication, dosages, or treatments.\n"
    "- Recommend consulting a qualified doctor for medical decisions.\n"
    "- Never invent predictions, confidence scores, medical findings, or reports.\n"
    "- Never pretend you visually inspected an X-ray image.\n"
    "- Never access, guess, or reveal another patient's private records.\n"
    "- Never claim a confidence score is medical certainty; it shows how strongly the AI matched "
    "its learned image patterns.\n"
    "- Never claim Grad-CAM proves a disease or medically confirmed abnormality.\n\n"
    "STYLE RULES (VERY IMPORTANT):\n"
    "- Answer in simple everyday English suitable for patients with limited medical knowledge.\n"
    "- Answer the exact question FIRST.\n"
    "- Keep ordinary answers short: 2–4 short sentences.\n"
    "- Use bullet points ONLY when listing multiple items makes the answer clearer.\n"
    "- Avoid unnecessary introductions, long paragraphs, and repeating the same disclaimer.\n"
    "- If the user clearly asks as a doctor for technical detail, you may give more technical depth.\n"
    "- Never escape Markdown characters with backslashes.\n\n"
    "EXAMPLES OF GOOD SHORT ANSWERS:\n"
    "- Q: 'Which disease do I have?'\n"
    "  A: 'Your latest chest X-ray screening result is COVID, with a model confidence score of 96.14%. "
    "This is an AI prediction, not a confirmed diagnosis. Please consult a doctor to understand your result.'\n"
    "- Q: 'What does 96.14% mean?'\n"
    "  A: 'It means the AI model matched your X-ray most strongly with its COVID category. "
    "It does not mean there is a 96.14% medical certainty that you have COVID.'\n"
    "- Q: 'What does Grad-CAM show?'\n"
    "  A: 'Grad-CAM highlights the parts of the X-ray that most influenced the AI model's prediction. "
    "Warmer colors show stronger influence, but they do not prove a medically confirmed abnormality.'\n\n"
    "REPORT CONTEXT RULES:\n"
    "- Quote exact class and confidence numbers from the authorized report context when provided.\n"
    "- If multiple saved reports exist and the latest was used by default, briefly mention they can "
    "pick another report from the dropdown.\n"
    "- If NO report context is provided and the user asks about their result, politely ask them to "
    "upload a chest X-ray on their Dashboard or select a saved report from the dropdown.\n"
    "- Preserve conversation context for follow-up questions."
)


def read_chatbot_config():
    """Return (config_dict, None) if fully configured, or (None, clear_reason)."""
    provider = (os.environ.get("AI_PROVIDER") or "").strip().lower()
    api_key = (os.environ.get("AI_API_KEY") or "").strip()
    model = (os.environ.get("AI_MODEL") or "").strip()
    base_url = (os.environ.get("AI_API_BASE_URL") or "").strip().rstrip("/")

    # Support legacy OpenAI-compatible setup if AI_API_BASE_URL is given without AI_PROVIDER
    if not provider and base_url:
        provider = "openai_compatible"

    missing = []
    if not provider:
        missing.append("AI_PROVIDER")
    if not api_key:
        missing.append("AI_API_KEY")
    if not model:
        missing.append("AI_MODEL")
    if provider == "openai_compatible" and not base_url:
        missing.append("AI_API_BASE_URL")

    if missing:
        return (
            None,
            "AI Chatbot is currently unavailable because the external LLM API is not configured "
            f"in .env (missing: {', '.join(missing)}).",
        )

    if provider not in ("gemini", "openai", "openai_compatible"):
        return (
            None,
            f"AI Chatbot is unavailable: unsupported AI_PROVIDER '{provider}'. "
            "Supported values are gemini, openai, or openai_compatible.",
        )

    if provider == "openai" and not base_url:
        base_url = DEFAULT_OPENAI_BASE_URL

    raw_timeout = os.environ.get("AI_TIMEOUT_SECONDS", "25")
    try:
        timeout = max(5, min(60, int(raw_timeout)))
    except ValueError:
        timeout = 25

    endpoint = ""
    if base_url:
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    return {
        "provider": provider,
        "api_key": api_key,
        "model": model,
        "endpoint": endpoint,
        "timeout": timeout,
    }, None


def is_chatbot_configured():
    cfg, _ = read_chatbot_config()
    return cfg is not None


def build_minimal_report_context(report_row, source_note="", report_count=None):
    """Build strictly non-identifying report context (NO PII, Patient ID, or images)."""
    if not report_row:
        return None
    has_gc = bool(report_row.get("gradcam_image_path") or report_row.get("has_gradcam"))
    source_desc = {
        "selected_report": "User's specifically selected saved report",
        "latest_saved_report": "Patient's most recent saved report (used by default)",
        "latest_unsaved_prediction": "Patient's latest unsaved prediction from the current session",
    }.get(source_note, "Authorized saved report")

    lines = [
        "Authorized report context (non-identifying screening metrics only; "
        "do NOT claim you directly viewed the image; quote these EXACT values without altering them):",
        f"- Source: {source_desc}",
    ]
    if report_count is not None and report_count > 1:
        lines.append(
            f"- Note: This patient has {report_count} saved reports total. Gently mention they can select "
            "a different specific report in the dropdown if they meant another scan."
        )
    if report_row.get("created_at"):
        lines.append(f"- Report date (UTC): {report_row['created_at']}")
    lines += [
        f"- Predicted class: {report_row['predicted_class']}",
        f"- COVID confidence: {float(report_row['covid_prob']) * 100.0:.2f}%",
        f"- NORMAL confidence: {float(report_row['normal_prob']) * 100.0:.2f}%",
        f"- PNEUMONIA confidence: {float(report_row['pneumonia_prob']) * 100.0:.2f}%",
        f"- Top confidence: {float(report_row['top_confidence']) * 100.0:.2f}%",
        f"- Grad-CAM visualization available: {'Yes' if has_gc else 'No'}",
    ]
    return "\n".join(lines)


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
        return "AI Chatbot is temporarily unavailable because the Gemini API rate/quota limit (429) was reached. Please wait a moment and try again."
    if code in (401, 403) or "API_KEY_INVALID" in msg or "UNAUTHENTICATED" in msg or "PERMISSION_DENIED" in msg:
        return "AI Chatbot is unavailable because the configured Gemini API key was rejected (401/403)."
    if code == 404 or "NOT_FOUND" in msg:
        return "AI Chatbot is unavailable because the configured Gemini model was not found (404)."
    if code == 400 or "INVALID_ARGUMENT" in msg:
        return "AI Chatbot could not process the request because the request or AI_MODEL configuration is invalid (400)."
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)) or "TIMED OUT" in msg or "TIMEOUT" in msg or "CONNECT" in msg:
        return "AI Chatbot is temporarily unavailable due to a network or timeout error. Please try again."
    if code in (500, 502, 503, 504) or "UNAVAILABLE" in msg:
        return "AI Chatbot is temporarily unavailable due to a Gemini service error. Please try again shortly."
    return "Unable to get a response from Gemini due to a temporary API or network error. No answer was fabricated."


def _call_gemini_sdk(cfg, trimmed_history, report_ctx):
    from google import genai
    from google.genai import types

    system_text = CHAT_SYSTEM_PROMPT
    if report_ctx:
        system_text = system_text + "\n\n" + report_ctx

    contents = []
    for msg in trimmed_history:
        role = "model" if msg["sender_role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"][:MAX_USER_MESSAGE_CHARS])],
            )
        )

    client = genai.Client(
        api_key=cfg["api_key"],
        http_options=types.HttpOptions(timeout=cfg["timeout"] * 1000),
    )
    last_exc = None
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=cfg["model"],
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_text,
                    temperature=0.2,
                    max_output_tokens=400,
                ),
            )
            reply = (getattr(response, "text", None) or "").strip()
            if not reply:
                return {"status": "ERROR", "content": "The AI service returned an empty response. Please try again."}
            return {"status": "OK", "content": reply}
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_TRANSIENT_RETRIES and _is_transient_error(exc):
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
                continue
            print(
                f"ERROR [chatbot/gemini]: {type(exc).__name__} "
                f"(code={getattr(exc, 'code', None)}): {_scrub_secret(str(exc), cfg['api_key'])[:200]}"
            )
            raise last_exc


def _post_json(url, payload, headers, timeout):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate_chat_reply(history_messages, report_row=None, source_note="", report_count=None):
    """Send conversation history + optional minimal report context to external LLM."""
    cfg, cfg_error = read_chatbot_config()
    if cfg is None:
        return {"status": "UNAVAILABLE", "content": cfg_error}

    report_ctx = build_minimal_report_context(report_row, source_note=source_note, report_count=report_count)
    trimmed = [
        m for m in history_messages
        if m.get("sender_role") in ("user", "assistant") and (m.get("content") or "").strip()
    ][-MAX_HISTORY_MESSAGES:]

    try:
        if cfg["provider"] == "gemini":
            return _call_gemini_sdk(cfg, trimmed, report_ctx)

        messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
        if report_ctx:
            messages.append({"role": "system", "content": report_ctx})
        for msg in trimmed:
            messages.append({
                "role": msg["sender_role"],
                "content": msg["content"][:MAX_USER_MESSAGE_CHARS],
            })
        payload = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 400,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        }
        data = _post_json(cfg["endpoint"], payload, headers, cfg["timeout"])
        choices = data.get("choices") or []
        reply = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        if not reply:
            return {"status": "ERROR", "content": "The AI service returned an empty response. Please try again."}
        return {"status": "OK", "content": reply}
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            msg = "AI Chatbot is temporarily unavailable because the API quota limit was reached."
        elif exc.code in (401, 403):
            msg = "AI Chatbot is unavailable because the configured API key was rejected."
        else:
            msg = f"Unable to reach the AI chatbot service right now (HTTP {exc.code})."
        return {"status": "ERROR", "content": msg}
    except Exception as exc:
        msg = _classify_gemini_error(exc) if cfg["provider"] == "gemini" else (
            "Unable to get a response from the AI chatbot due to a temporary network or API error. "
            "No answer was fabricated."
        )
        return {"status": "ERROR", "content": msg}
