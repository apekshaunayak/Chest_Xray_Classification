"""Authentication, session, CSRF, validation, and role-based access helpers."""

from functools import wraps
import hmac
import re
import secrets
from urllib.parse import urlsplit

from flask import abort, current_app, g, redirect, request, session, url_for
from email_validator import EmailNotValidError, validate_email as _ev_validate_email
import phonenumbers
from phonenumbers import NumberParseException, PhoneNumberFormat, PhoneNumberType

from db import get_connection, get_db_path

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PATIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,31}$")
REG_NO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9/_-]{2,39}$")


def get_or_create_csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_hex(32)
        session["_csrf_token"] = token
    return token


def verify_csrf_token():
    sent = request.form.get("csrf_token", "")
    expected = session.get("_csrf_token", "")
    if not sent or not expected or not hmac.compare_digest(sent, expected):
        abort(400, description="Invalid or missing security (CSRF) token. Please refresh and try again.")


def is_safe_redirect_target(target):
    if not target:
        return False
    parts = urlsplit(target)
    return not parts.scheme and not parts.netloc and target.startswith("/") and not target.startswith("//")


def load_current_user():
    """Load the signed-in user (never including password_hash) into flask.g."""
    user_id = session.get("user_id")
    if not user_id:
        g.current_user = None
        return None

    conn = get_connection(get_db_path(current_app))
    try:
        row = conn.execute(
            """
            SELECT u.id, u.full_name, u.email, u.role, u.contact_details, u.is_active, u.created_at,
                   p.id AS patient_record_id, p.patient_id AS patient_code,
                   d.id AS doctor_record_id, d.qualification, d.registration_number,
                   d.approval_status
            FROM users u
            LEFT JOIN patients p ON p.user_id = u.id
            LEFT JOIN doctors d ON d.user_id = u.id
            WHERE u.id = ?
            """,
            (user_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None or not row["is_active"]:
        session.clear()
        g.current_user = None
        return None

    g.current_user = dict(row)
    return g.current_user


def is_approved_doctor(user):
    return bool(user and user["role"] == "doctor" and user["approval_status"] == "APPROVED")


def can_run_predictions(user):
    if not user:
        return False
    if user["role"] in ("patient", "admin"):
        return True
    return is_approved_doctor(user)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.current_user is None:
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def role_required(*roles):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.current_user is None:
                return redirect(url_for("login", next=request.path))
            if g.current_user["role"] not in roles:
                abort(403, description="You do not have permission to access this page.")
            return view(*args, **kwargs)

        return wrapped

    return decorator


def approved_doctor_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = g.current_user
        if user is None:
            return redirect(url_for("login", next=request.path))
        if user["role"] != "doctor":
            abort(403, description="Doctor access is required for this page.")
        if user["approval_status"] != "APPROVED":
            return redirect(url_for("doctor_status"))
        return view(*args, **kwargs)

    return wrapped


def validate_email(email):
    if not email or len(email) > 254 or not EMAIL_RE.match(email):
        return False
    try:
        _ev_validate_email(email, check_deliverability=False)
        return True
    except EmailNotValidError:
        return False


SUPPORTED_PHONE_REGIONS = (
    ("IN", "India (+91)"),
    ("US", "United States (+1)"),
    ("GB", "United Kingdom (+44)"),
    ("CA", "Canada (+1)"),
    ("AU", "Australia (+61)"),
    ("AE", "United Arab Emirates (+971)"),
    ("SG", "Singapore (+65)"),
    ("DE", "Germany (+49)"),
    ("FR", "France (+33)"),
)
_SUPPORTED_REGION_CODES = {code for code, _label in SUPPORTED_PHONE_REGIONS}


def normalize_phone_region(region):
    code = (region or "IN").strip().upper()
    return code if code in _SUPPORTED_REGION_CODES else "IN"


def validate_and_normalize_phone(raw_phone, default_region="IN"):
    """Validate phone number with libphonenumber and return (e164, error).

    Format validation only — does NOT prove phone ownership or send SMS.
    Supports Indian mobile numbers (default +91) and international numbers
    when a country code is selected or typed with a leading '+'.
    """
    value = (raw_phone or "").strip()
    if not value:
        return None, "Please enter your mobile number."
    region = normalize_phone_region(default_region)
    try:
        parsed = phonenumbers.parse(value, region)
    except NumberParseException:
        return None, "Please enter a valid mobile number (include country code if outside India)."

    if not phonenumbers.is_possible_number(parsed) or not phonenumbers.is_valid_number(parsed):
        return None, "Please enter a valid mobile number."

    num_type = phonenumbers.number_type(parsed)
    if num_type not in (PhoneNumberType.MOBILE, PhoneNumberType.FIXED_LINE_OR_MOBILE):
        return None, "Please enter a valid mobile phone number (landlines or toll-free numbers are not supported)."

    return phonenumbers.format_number(parsed, PhoneNumberFormat.E164), None


def validate_password(password, confirm_password):
    if not password or len(password) < 8:
        return "Password must be at least 8 characters long."
    if password != confirm_password:
        return "Passwords do not match."
    return None


def validate_patient_id(patient_id):
    return bool(patient_id and PATIENT_ID_RE.match(patient_id))


def validate_reg_number(reg_no):
    return bool(reg_no and REG_NO_RE.match(reg_no))
