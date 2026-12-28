"""Email OTP verification using configurable Gmail/SMTP with strict security.

Never uses fake/hardcoded OTPs, never pretends an email was sent when SMTP is
unconfigured, and never logs OTP values, passwords, or secrets.
"""

from email.message import EmailMessage
import html as _html
import os
import re
import secrets
import smtplib
import ssl
import time

from werkzeug.security import check_password_hash, generate_password_hash

from db import log_audit, utc_now_iso

OTP_CODE_RE = re.compile(r"^\d{6}$")


def _int_env(name, default, minimum=1):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= minimum else default
    except ValueError:
        return default


def _bool_env(name, default=False):
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def get_verification_limits():
    return {
        "expiry_seconds": _int_env("OTP_EXPIRY_SECONDS", 300, minimum=30),
        "max_attempts": _int_env("OTP_MAX_ATTEMPTS", 5, minimum=1),
        "resend_cooldown_seconds": _int_env("OTP_RESEND_COOLDOWN_SECONDS", 60, minimum=5),
        "max_sends_per_hour": _int_env("OTP_MAX_SENDS_PER_HOUR", 5, minimum=1),
        "max_ip_sends_per_hour": _int_env("OTP_MAX_IP_SENDS_PER_HOUR", 15, minimum=1),
        "max_ip_verifies_per_15m": _int_env("OTP_MAX_IP_VERIFIES_PER_15M", 30, minimum=5),
        "verified_ttl_seconds": _int_env("VERIFIED_TTL_SECONDS", 1800, minimum=60),
    }


def _scrub(text, secrets_list):
    safe = str(text or "")
    for secret in secrets_list:
        if secret and len(secret) >= 4:
            safe = safe.replace(secret, "[REDACTED]")
    return safe[:240]


# -------------------- Provider Configuration --------------------
def get_email_config():
    host = (os.environ.get("SMTP_HOST") or "").strip()
    username = (os.environ.get("SMTP_USERNAME") or "").strip()
    password = os.environ.get("SMTP_PASSWORD") or ""
    port = _int_env("SMTP_PORT", 587, minimum=1)
    use_ssl = _bool_env("SMTP_USE_SSL", default=(port == 465))
    use_tls = _bool_env("SMTP_USE_TLS", default=(not use_ssl))
    from_email = (os.environ.get("SMTP_FROM_EMAIL") or username).strip()
    from_name = (os.environ.get("SMTP_FROM_NAME") or "Chest X-ray Analysis Portal").strip()

    configured = bool(host and username and password and from_email)
    return {
        "configured": configured,
        "host": host,
        "port": port,
        "username": username,
        "password": password,
        "use_ssl": use_ssl,
        "use_tls": use_tls,
        "from_email": from_email,
        "from_name": from_name,
    }


def get_provider_status():
    return {
        "email_configured": get_email_config()["configured"],
    }


def _sanitize_header(value, max_len=200):
    """Strip CR/LF and control characters to prevent email header injection."""
    cleaned = re.sub(r"[\r\n\x00-\x1f\x7f]+", " ", str(value or "")).strip()
    return cleaned[:max_len]


def get_admin_support_email():
    """Return configured ADMIN_SUPPORT_EMAIL (never hardcoded)."""
    return _sanitize_header(os.environ.get("ADMIN_SUPPORT_EMAIL") or "", max_len=254)


def _send_smtp_message(msg, secrets_list=None, log_tag="EMAIL_ERROR"):
    """Send an EmailMessage using the single shared SMTP configuration."""
    cfg = get_email_config()
    if not cfg["configured"]:
        return {
            "ok": False,
            "configured": False,
            "status": "UNCONFIGURED",
            "error": "Email service is not configured on the server.",
        }
    scrub_items = [cfg["password"]] + list(secrets_list or [])
    try:
        context = ssl.create_default_context()
        if cfg["use_ssl"]:
            with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=12, context=context) as server:
                server.login(cfg["username"], cfg["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=12) as server:
                server.ehlo()
                if cfg["use_tls"]:
                    server.starttls(context=context)
                    server.ehlo()
                server.login(cfg["username"], cfg["password"])
                server.send_message(msg)
        return {"ok": True, "configured": True, "status": "SENT", "error": None}
    except smtplib.SMTPAuthenticationError:
        print(f"{log_tag}: SMTP authentication failed.")
        return {
            "ok": False,
            "configured": True,
            "status": "FAILED",
            "error": "Email service failed to authenticate. Please contact the administrator.",
        }
    except Exception as exc:
        safe_msg = _scrub(type(exc).__name__, scrub_items)
        print(f"{log_tag}: {safe_msg}")
        return {
            "ok": False,
            "configured": True,
            "status": "FAILED",
            "error": "Could not send email right now. Please try again later.",
        }


# -------------------- Real Email Sender --------------------
def send_email_otp(to_email, otp_code, expiry_seconds=300):
    cfg = get_email_config()
    if not cfg["configured"]:
        return {
            "ok": False,
            "configured": False,
            "error": (
                "Email verification is currently unavailable because SMTP is not "
                "configured on the server."
            ),
        }

    minutes = max(1, round(expiry_seconds / 60))
    msg = EmailMessage()
    msg["Subject"] = "Your Email Verification Code"
    msg["From"] = f"{_sanitize_header(cfg['from_name'])} <{_sanitize_header(cfg['from_email'])}>"
    msg["To"] = _sanitize_header(to_email, max_len=254)
    msg.set_content(
        "Your Chest X-ray Analysis & Classification verification code is:\n\n"
        f"    {otp_code}\n\n"
        f"This code expires in {minutes} minute(s).\n"
        "If you did not request this code, you can safely ignore this email."
    )
    res = _send_smtp_message(msg, secrets_list=[otp_code], log_tag="EMAIL_OTP_ERROR")
    if res["ok"]:
        return {"ok": True, "configured": True, "error": None}
    return {
        "ok": False,
        "configured": res["configured"],
        "error": (
            "Email verification service failed to authenticate. Please contact the administrator."
            if "authenticate" in (res.get("error") or "")
            else "Could not send verification email right now. Please try again later."
        ),
    }


def send_support_query_notification(query_data):
    """Send a professional HTML + text notification for a new support query to ADMIN_SUPPORT_EMAIL."""
    admin_email = get_admin_support_email()
    if not admin_email:
        return {
            "ok": False,
            "configured": False,
            "status": "UNCONFIGURED",
            "error": "ADMIN_SUPPORT_EMAIL is not configured in .env.",
        }
    cfg = get_email_config()
    if not cfg["configured"]:
        return {
            "ok": False,
            "configured": False,
            "status": "UNCONFIGURED",
            "error": "SMTP email service is not configured in .env.",
        }

    is_patient = query_data.get("sender_type") == "patient"
    source_label = "Logged-in Patient" if is_patient else "Public Visitor"
    qid = _sanitize_header(query_data.get("query_id"), 40)
    sender_name = _sanitize_header(query_data.get("sender_name"), 120)
    sender_email = _sanitize_header(query_data.get("sender_email"), 254)
    patient_code = _sanitize_header(query_data.get("patient_code") or "", 40) if is_patient else ""
    subject_clean = _sanitize_header(query_data.get("subject"), 150)
    created_at = _sanitize_header(query_data.get("created_at"), 40)
    message_text = str(query_data.get("message") or "").strip()

    msg = EmailMessage()
    msg["Subject"] = _sanitize_header(f"[{qid}] Support Query ({source_label}): {subject_clean}", 180)
    msg["From"] = f"{_sanitize_header(cfg['from_name'])} <{_sanitize_header(cfg['from_email'])}>"
    msg["To"] = admin_email
    msg["Reply-To"] = sender_email

    plain_lines = [
        "New Support Query Received — Chest X-ray Analysis & Classification",
        "=" * 64,
        f"Query ID    : {qid}",
        f"Source      : {source_label}",
        f"Sender Name : {sender_name}",
        f"Sender Email: {sender_email}",
    ]
    if is_patient and patient_code:
        plain_lines.append(f"Patient ID  : {patient_code}")
    plain_lines += [
        f"Submitted At: {created_at}",
        f"Subject     : {subject_clean}",
        "",
        "Message:",
        message_text,
    ]
    msg.set_content("\n".join(plain_lines))

    pid_row_html = (
        f"<tr><td style='padding:6px 10px;color:#4b5d73;font-weight:600;'>Patient ID</td>"
        f"<td style='padding:6px 10px;color:#162436;font-weight:700;'>{_html.escape(patient_code)}</td></tr>"
        if (is_patient and patient_code)
        else ""
    )
    badge_bg = "#ecfdf3" if is_patient else "#eff6ff"
    badge_fg = "#067647" if is_patient else "#1a5fb4"
    escaped_msg = _html.escape(message_text).replace("\n", "<br>")

    html_body = (
        "<!DOCTYPE html><html><body style='margin:0;padding:20px;background:#eef3f8;"
        "font-family:Segoe UI,Arial,sans-serif;color:#162436;'>"
        "<div style='max-width:620px;margin:0 auto;background:#ffffff;border:1px solid #d6e0ea;"
        "border-radius:8px;overflow:hidden;'>"
        "<div style='background:#0f2942;color:#ffffff;padding:16px 22px;'>"
        "<h2 style='margin:0;font-size:18px;'>New Support Query Received</h2>"
        "<p style='margin:4px 0 0;font-size:13px;color:#d6e4f0;'>"
        "Chest X-ray Analysis &amp; Classification Portal</p></div>"
        "<div style='padding:20px 22px;'>"
        f"<span style='display:inline-block;padding:3px 10px;border-radius:999px;"
        f"font-size:12px;font-weight:700;background:{badge_bg};color:{badge_fg};'>"
        f"{_html.escape(source_label)}</span>"
        "<table style='width:100%;border-collapse:collapse;margin-top:14px;font-size:14px;'>"
        f"<tr><td style='padding:6px 10px;color:#4b5d73;font-weight:600;width:130px;'>Query ID</td>"
        f"<td style='padding:6px 10px;color:#0f2942;font-weight:700;'>{_html.escape(qid)}</td></tr>"
        f"<tr><td style='padding:6px 10px;color:#4b5d73;font-weight:600;'>Sender Name</td>"
        f"<td style='padding:6px 10px;'>{_html.escape(sender_name)}</td></tr>"
        f"<tr><td style='padding:6px 10px;color:#4b5d73;font-weight:600;'>Sender Email</td>"
        f"<td style='padding:6px 10px;'>{_html.escape(sender_email)}</td></tr>"
        f"{pid_row_html}"
        f"<tr><td style='padding:6px 10px;color:#4b5d73;font-weight:600;'>Submitted At</td>"
        f"<td style='padding:6px 10px;'>{_html.escape(created_at)}</td></tr>"
        f"<tr><td style='padding:6px 10px;color:#4b5d73;font-weight:600;'>Subject</td>"
        f"<td style='padding:6px 10px;font-weight:600;'>{_html.escape(subject_clean)}</td></tr>"
        "</table>"
        "<div style='margin-top:16px;padding:14px 16px;background:#f7fafc;"
        "border:1px solid #d6e0ea;border-left:4px solid #1a5fb4;border-radius:6px;"
        "font-size:14px;line-height:1.6;'>"
        f"{escaped_msg}</div>"
        "<p style='margin:16px 0 0;font-size:12px;color:#4b5d73;'>"
        "Reply from the Admin Dashboard Support Inbox to record your response in the portal.</p>"
        "</div></div></body></html>"
    )
    msg.add_alternative(html_body, subtype="html")
    return _send_smtp_message(msg, log_tag="SUPPORT_NOTIFY_ERROR")


def send_support_reply_email(query_data, reply_text, replied_at):
    """Send an administrator reply email to the query sender via shared SMTP."""
    cfg = get_email_config()
    if not cfg["configured"]:
        return {
            "ok": False,
            "configured": False,
            "status": "UNCONFIGURED",
            "error": "SMTP email service is not configured in .env.",
        }

    qid = _sanitize_header(query_data.get("query_id"), 40)
    sender_name = _sanitize_header(query_data.get("sender_name"), 120)
    sender_email = _sanitize_header(query_data.get("sender_email"), 254)
    subject_clean = _sanitize_header(query_data.get("subject"), 150)
    replied_at_clean = _sanitize_header(replied_at, 40)
    reply_clean = str(reply_text or "").strip()

    msg = EmailMessage()
    msg["Subject"] = _sanitize_header(f"Re: [{qid}] {subject_clean}", 180)
    msg["From"] = f"{_sanitize_header(cfg['from_name'])} <{_sanitize_header(cfg['from_email'])}>"
    msg["To"] = sender_email

    msg.set_content(
        f"Hello {sender_name},\n\n"
        f"An administrator has replied to your support query ({qid}):\n"
        f"Subject: {subject_clean}\n"
        f"Replied At: {replied_at_clean}\n\n"
        f"{reply_clean}\n\n"
        "Regards,\n"
        f"{cfg['from_name']}"
    )

    escaped_reply = _html.escape(reply_clean).replace("\n", "<br>")
    html_body = (
        "<!DOCTYPE html><html><body style='margin:0;padding:20px;background:#eef3f8;"
        "font-family:Segoe UI,Arial,sans-serif;color:#162436;'>"
        "<div style='max-width:620px;margin:0 auto;background:#ffffff;border:1px solid #d6e0ea;"
        "border-radius:8px;overflow:hidden;'>"
        "<div style='background:#0f2942;color:#ffffff;padding:16px 22px;'>"
        "<h2 style='margin:0;font-size:18px;'>Support Query Reply</h2>"
        "<p style='margin:4px 0 0;font-size:13px;color:#d6e4f0;'>"
        "Chest X-ray Analysis &amp; Classification Portal</p></div>"
        "<div style='padding:20px 22px;font-size:14px;line-height:1.6;'>"
        f"<p style='margin:0 0 12px;'>Hello <strong>{_html.escape(sender_name)}</strong>,</p>"
        f"<p style='margin:0 0 12px;'>An administrator has replied to your support query "
        f"<strong>{_html.escape(qid)}</strong> (<em>{_html.escape(subject_clean)}</em>):</p>"
        "<div style='padding:14px 16px;background:#f7fafc;border:1px solid #d6e0ea;"
        "border-left:4px solid #067647;border-radius:6px;'>"
        f"{escaped_reply}</div>"
        f"<p style='margin:14px 0 0;font-size:12px;color:#4b5d73;'>Replied on {_html.escape(replied_at_clean)}</p>"
        "</div></div></body></html>"
    )
    msg.add_alternative(html_body, subtype="html")
    return _send_smtp_message(msg, log_tag="SUPPORT_REPLY_ERROR")


def check_and_record_rate_limit(conn, bucket_key, max_events, window_seconds, now_ts=None):
    """Generic persistent SQLite rate limiter reused by public contact form."""
    now = int(now_ts if now_ts is not None else time.time())
    if _count_rate_events(conn, bucket_key, window_seconds, now) >= max_events:
        conn.commit()
        return False
    _record_rate_event(conn, bucket_key, now)
    conn.commit()
    return True


# -------------------- Rate Limiting Helpers --------------------
def _count_rate_events(conn, bucket_key, window_seconds, now_ts):
    cutoff = now_ts - window_seconds
    conn.execute(
        "DELETE FROM verification_rate_limits WHERE bucket_key = ? AND created_at < ?",
        (bucket_key, cutoff),
    )
    return conn.execute(
        "SELECT COUNT(*) FROM verification_rate_limits WHERE bucket_key = ? AND created_at >= ?",
        (bucket_key, cutoff),
    ).fetchone()[0]


def _record_rate_event(conn, bucket_key, now_ts):
    conn.execute(
        "INSERT INTO verification_rate_limits (bucket_key, created_at) VALUES (?, ?)",
        (bucket_key, now_ts),
    )


# -------------------- OTP Lifecycle --------------------
def generate_otp_code():
    return f"{secrets.randbelow(1_000_000):06d}"


def issue_otp(conn, reg_session_id, channel, target, client_ip, sender_fn=None, now_ts=None):
    """Validate rate limits, send a real email OTP, and store only its secure hash."""
    if channel != "email":
        return {
            "ok": False,
            "status_code": 400,
            "error": "Only email OTP verification is supported.",
            "configured": False,
        }

    limits = get_verification_limits()
    now_ts = int(now_ts if now_ts is not None else time.time())
    ip_key = f"send_ip:{client_ip or 'unknown'}"
    target_key = f"send:email:{target}"

    if sender_fn is None and not get_email_config()["configured"]:
        return {
            "ok": False,
            "status_code": 503,
            "configured": False,
            "error": (
                "Email verification is currently unavailable because SMTP is not "
                "configured on the server."
            ),
        }

    # Check resend cooldown against latest OTP for this session + email
    latest = conn.execute(
        """
        SELECT created_at FROM registration_otps
        WHERE reg_session_id = ? AND channel = 'email' AND target = ?
        ORDER BY id DESC LIMIT 1
        """,
        (reg_session_id, target),
    ).fetchone()
    if latest:
        elapsed = now_ts - latest["created_at"]
        if elapsed < limits["resend_cooldown_seconds"]:
            wait_s = limits["resend_cooldown_seconds"] - elapsed
            return {
                "ok": False,
                "status_code": 429,
                "configured": True,
                "retry_after": wait_s,
                "error": f"Please wait {wait_s} seconds before requesting another code.",
            }

    # Check hourly limits (per target and per IP)
    if _count_rate_events(conn, target_key, 3600, now_ts) >= limits["max_sends_per_hour"]:
        conn.commit()
        return {
            "ok": False,
            "status_code": 429,
            "configured": True,
            "error": "Maximum OTP requests reached for this email address. Please try again in an hour.",
        }
    if _count_rate_events(conn, ip_key, 3600, now_ts) >= limits["max_ip_sends_per_hour"]:
        conn.commit()
        return {
            "ok": False,
            "status_code": 429,
            "configured": True,
            "error": "Too many verification requests from your network. Please try again later.",
        }

    otp_code = generate_otp_code()
    if sender_fn is None:
        send_result = send_email_otp(target, otp_code, expiry_seconds=limits["expiry_seconds"])
    else:
        send_result = sender_fn(target, otp_code, limits["expiry_seconds"])

    if send_result.get("configured", True):
        _record_rate_event(conn, target_key, now_ts)
        _record_rate_event(conn, ip_key, now_ts)

    if not send_result.get("ok"):
        log_audit(
            conn,
            None,
            "OTP_SEND_FAILED",
            "email",
            None,
            f"configured={bool(send_result.get('configured'))}",
        )
        conn.commit()
        return {
            "ok": False,
            "status_code": 503 if not send_result.get("configured") else 502,
            "configured": bool(send_result.get("configured")),
            "error": send_result.get("error") or "Failed to send verification code.",
        }

    # Invalidate previously issued unused OTPs and prior unconsumed verifications for this session
    conn.execute(
        """
        UPDATE registration_otps
        SET is_used = 1,
            verified_epoch = CASE WHEN verified_epoch IS NOT NULL THEN 0 ELSE verified_epoch END
        WHERE reg_session_id = ? AND channel = 'email' AND consumed_at IS NULL
        """,
        (reg_session_id,),
    )

    otp_hash = generate_password_hash(otp_code)
    expires_at = now_ts + limits["expiry_seconds"]
    conn.execute(
        """
        INSERT INTO registration_otps (
            reg_session_id, channel, target, otp_hash, expires_at,
            attempts, max_attempts, is_used, created_at
        ) VALUES (?, 'email', ?, ?, ?, 0, ?, 0, ?)
        """,
        (reg_session_id, target, otp_hash, expires_at, limits["max_attempts"], now_ts),
    )
    log_audit(conn, None, "OTP_SENT", "email", None, "channel=email")
    conn.commit()

    return {
        "ok": True,
        "status_code": 200,
        "configured": True,
        "expires_in": limits["expiry_seconds"],
        "cooldown": limits["resend_cooldown_seconds"],
        "message": "A 6-digit verification code has been sent to your email address.",
    }


def verify_otp(conn, reg_session_id, channel, target, submitted_otp, client_ip, now_ts=None):
    """Verify a submitted email OTP against its stored hash with attempt/expiry checks."""
    if channel != "email":
        return {"ok": False, "status_code": 400, "error": "Only email OTP verification is supported."}

    limits = get_verification_limits()
    now_ts = int(now_ts if now_ts is not None else time.time())
    verify_ip_key = f"verify_ip:{client_ip or 'unknown'}"

    if _count_rate_events(conn, verify_ip_key, 900, now_ts) >= limits["max_ip_verifies_per_15m"]:
        conn.commit()
        return {
            "ok": False,
            "status_code": 429,
            "error": "Too many verification attempts. Please wait a few minutes and try again.",
        }
    _record_rate_event(conn, verify_ip_key, now_ts)

    code = (submitted_otp or "").strip()
    if not OTP_CODE_RE.match(code):
        conn.commit()
        return {"ok": False, "status_code": 400, "error": "Please enter the 6-digit verification code."}

    row = conn.execute(
        """
        SELECT id, otp_hash, expires_at, attempts, max_attempts, is_used, verified_at, consumed_at
        FROM registration_otps
        WHERE reg_session_id = ? AND channel = 'email' AND target = ?
        ORDER BY id DESC LIMIT 1
        """,
        (reg_session_id, target),
    ).fetchone()

    if row is None:
        conn.commit()
        return {
            "ok": False,
            "status_code": 404,
            "error": "No active verification code found. Please request a new code.",
        }

    if row["verified_at"] or row["consumed_at"]:
        conn.commit()
        return {
            "ok": False,
            "status_code": 400,
            "error": "This verification code has already been used.",
        }

    if row["is_used"]:
        conn.commit()
        return {
            "ok": False,
            "status_code": 400,
            "error": "This verification code is no longer valid. Please request a new code.",
        }

    if now_ts > row["expires_at"]:
        conn.execute("UPDATE registration_otps SET is_used = 1 WHERE id = ?", (row["id"],))
        log_audit(conn, None, "OTP_EXPIRED", "email", row["id"], "channel=email")
        conn.commit()
        return {
            "ok": False,
            "status_code": 400,
            "error": "This verification code has expired. Please request a new code.",
        }

    if row["attempts"] >= row["max_attempts"]:
        conn.execute("UPDATE registration_otps SET is_used = 1 WHERE id = ?", (row["id"],))
        conn.commit()
        return {
            "ok": False,
            "status_code": 429,
            "error": "Too many incorrect attempts. Please request a new verification code.",
        }

    if not check_password_hash(row["otp_hash"], code):
        new_attempts = row["attempts"] + 1
        if new_attempts >= row["max_attempts"]:
            conn.execute(
                "UPDATE registration_otps SET attempts = ?, is_used = 1 WHERE id = ?",
                (new_attempts, row["id"]),
            )
            log_audit(conn, None, "OTP_LOCKED", "email", row["id"], "channel=email")
            conn.commit()
            return {
                "ok": False,
                "status_code": 400,
                "error": "Incorrect verification code. Maximum attempts reached; please request a new code.",
            }
        conn.execute(
            "UPDATE registration_otps SET attempts = ? WHERE id = ?",
            (new_attempts, row["id"]),
        )
        remaining = row["max_attempts"] - new_attempts
        log_audit(conn, None, "OTP_VERIFY_FAILED", "email", row["id"], "channel=email")
        conn.commit()
        return {
            "ok": False,
            "status_code": 400,
            "error": f"Incorrect verification code. {remaining} attempt(s) remaining.",
        }

    verified_at = utc_now_iso()
    conn.execute(
        """
        UPDATE registration_otps
        SET is_used = 1, verified_at = ?, verified_epoch = ?
        WHERE id = ?
        """,
        (verified_at, now_ts, row["id"]),
    )
    log_audit(conn, None, "OTP_VERIFIED", "email", row["id"], "channel=email")
    conn.commit()
    return {
        "ok": True,
        "status_code": 200,
        "target": target,
        "message": "Email address verified successfully.",
    }


def get_valid_verification_id(conn, reg_session_id, channel, target, now_ts=None):
    """Return the verified OTP row id if unconsumed and within TTL, else None."""
    if not reg_session_id or not target or channel != "email":
        return None
    limits = get_verification_limits()
    now_ts = int(now_ts if now_ts is not None else time.time())
    cutoff = now_ts - limits["verified_ttl_seconds"]
    row = conn.execute(
        """
        SELECT id FROM registration_otps
        WHERE reg_session_id = ? AND channel = 'email' AND target = ?
          AND verified_at IS NOT NULL AND consumed_at IS NULL
          AND verified_epoch >= ?
        ORDER BY id DESC LIMIT 1
        """,
        (reg_session_id, target, cutoff),
    ).fetchone()
    return row["id"] if row else None


def get_active_verified_target(conn, reg_session_id, channel, now_ts=None):
    """Return the currently verified email for a session if unconsumed and valid."""
    if not reg_session_id or channel != "email":
        return None
    limits = get_verification_limits()
    now_ts = int(now_ts if now_ts is not None else time.time())
    cutoff = now_ts - limits["verified_ttl_seconds"]
    row = conn.execute(
        """
        SELECT target FROM registration_otps
        WHERE reg_session_id = ? AND channel = 'email'
          AND verified_at IS NOT NULL AND consumed_at IS NULL
          AND verified_epoch >= ?
        ORDER BY id DESC LIMIT 1
        """,
        (reg_session_id, cutoff),
    ).fetchone()
    return row["target"] if row else None


def consume_verification(conn, otp_row_id):
    conn.execute(
        "UPDATE registration_otps SET consumed_at = ? WHERE id = ?",
        (utc_now_iso(), otp_row_id),
    )
