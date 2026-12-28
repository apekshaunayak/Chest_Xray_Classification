"""Flask web application for Chest X-ray classification using DenseNet121.

Includes SQLite persistence and role-based authentication (Patient, Doctor, Admin):
  - Patients register with a unique manual Patient ID and view only their own reports.
  - Doctors register with qualification/registration number (PENDING until Admin approves).
  - Approved Doctors can search patients by Patient ID and run/save predictions.
  - Admin accounts have NO public registration; bootstrap via env vars:
      INITIAL_ADMIN_EMAIL, INITIAL_ADMIN_PASSWORD

Loads models/best_densenet121_model.keras, which already contains the exact
DenseNet121 preprocessing layers:
  Rescaling(1/255) -> Normalization(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

IMPORTANT: Pass raw RGB float32 pixel values in [0, 255] (shape 1x224x224x3)
directly to model.predict(). Do NOT call densenet.preprocess_input again.
"""

from datetime import timedelta
from pathlib import Path
import base64
import io
import os
import secrets
import shutil
import sqlite3
import threading

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, send_file, session, url_for
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from auth import (
    SUPPORTED_PHONE_REGIONS,
    approved_doctor_required,
    can_run_predictions,
    get_or_create_csrf_token,
    is_approved_doctor,
    is_safe_redirect_target,
    load_current_user,
    login_required,
    normalize_phone_region,
    role_required,
    validate_and_normalize_phone,
    validate_email,
    validate_password,
    validate_patient_id,
    validate_reg_number,
    verify_csrf_token,
)
from db import (
    DEFAULT_DB_PATH,
    INSTANCE_DIR,
    bootstrap_admin_from_env,
    get_connection,
    get_db_path,
    init_db,
    log_audit,
    utc_now_iso,
)
from chatbot import (
    MAX_USER_MESSAGE_CHARS,
    generate_chat_reply,
    is_chatbot_configured,
    read_chatbot_config,
)
from llm_explainer import (
    SUPPORTED_EXPLANATION_LANGUAGES,
    generate_ai_explanation,
    translate_explanation,
)
from report_utils import (
    generate_report_code,
    predict_with_gradcam,
    render_report_pdf_bytes,
)
from text_formatting import render_safe_markdown
from verification import (
    check_and_record_rate_limit,
    consume_verification,
    get_active_verified_target,
    get_provider_status,
    get_valid_verification_id,
    issue_otp,
    send_support_query_notification,
    send_support_reply_email,
    verify_otp,
)

# -------------------- Configuration --------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_densenet121_model.keras"
SECRET_KEY_FILE = INSTANCE_DIR / ".secret_key"
TEMP_UPLOADS_DIR = INSTANCE_DIR / "temp_uploads"
REPORTS_STORAGE_DIR = INSTANCE_DIR / "reports_storage"

# Must match src/train_densenet121.py: CLASSES = ["covid", "normal", "pneumonia"]
CLASS_LABELS = ["COVID", "NORMAL", "PNEUMONIA"]
IMG_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_UPLOAD_MB = 10
MAX_PREVIEW_DIM = 560

# Protect against huge image decompression bombs
Image.MAX_IMAGE_PIXELS = 40_000_000


def _load_or_create_secret_key():
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    if SECRET_KEY_FILE.exists():
        stored = SECRET_KEY_FILE.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored
    generated = secrets.token_hex(32)
    SECRET_KEY_FILE.write_text(generated, encoding="utf-8")
    return generated


app = Flask(__name__)
app.config["SECRET_KEY"] = _load_or_create_secret_key()
app.config["DB_PATH"] = str(DEFAULT_DB_PATH)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)

# -------------------- Model Loading --------------------
_model = None
_model_error = None
_predict_lock = threading.Lock()


def load_trained_model():
    """Load the saved DenseNet121 Keras model once at startup."""
    global _model, _model_error
    if not MODEL_PATH.exists():
        _model = None
        _model_error = f"Model file not found: {MODEL_PATH}"
        print(f"ERROR: {_model_error}")
        return

    try:
        from tensorflow import keras

        loaded = keras.models.load_model(str(MODEL_PATH), compile=False)
        input_shape = loaded.input_shape
        output_shape = loaded.output_shape
        if tuple(input_shape[1:]) != (IMG_SIZE[0], IMG_SIZE[1], 3):
            raise ValueError(f"Unexpected model input shape: {input_shape}")
        if output_shape[-1] != len(CLASS_LABELS):
            raise ValueError(f"Unexpected model output shape: {output_shape}")
        _model = loaded
        _model_error = None
        print(f"Loaded DenseNet121 model from: {MODEL_PATH}")
    except Exception as exc:
        _model = None
        _model_error = f"Failed to load prediction model: {exc}"
        print(f"ERROR: {_model_error}")


# -------------------- Hooks & Template Context --------------------
@app.before_request
def before_request_hook():
    load_current_user()
    if request.method == "POST":
        verify_csrf_token()


@app.context_processor
def inject_globals():
    user = g.get("current_user")
    new_support_count = 0
    if user and user.get("role") == "admin":
        try:
            conn = get_connection(get_db_path(app))
            try:
                new_support_count = conn.execute(
                    "SELECT COUNT(*) FROM support_queries WHERE status = 'NEW'"
                ).fetchone()[0]
            finally:
                conn.close()
        except sqlite3.Error:
            new_support_count = 0
    return {
        "current_user": user,
        "csrf_token": get_or_create_csrf_token,
        "model_ready": _model is not None,
        "can_predict": can_run_predictions(user),
        "explanation_languages": SUPPORTED_EXPLANATION_LANGUAGES,
        "new_support_query_count": new_support_count,
    }


app.jinja_env.filters["render_markdown"] = render_safe_markdown


# -------------------- Image & Prediction Helpers --------------------
def _encode_preview_data_uri(pil_img):
    """Re-encode the validated RGB image safely as an in-memory PNG data URI."""
    preview = pil_img.copy()
    preview.thumbnail((MAX_PREVIEW_DIM, MAX_PREVIEW_DIM), Image.BILINEAR)
    buf = io.BytesIO()
    preview.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def prepare_image(file_storage):
    """Validate an uploaded image and convert to (1, 224, 224, 3) float32 [0, 255].

    Matches src/train_densenet121.py (_load_one_image):
      convert('RGB') -> resize((224, 224), Image.BILINEAR)
    Does NOT apply normalization or preprocess_input because those layers are
    already saved inside best_densenet121_model.keras.
    """
    filename = secure_filename(file_storage.filename or "")
    if not filename:
        raise ValueError("Please select a chest X-ray image file before analyzing.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload a JPG, JPEG, or PNG image.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("The uploaded file is empty. Please choose a valid image.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_PIL_FORMATS:
                raise ValueError(
                    "Invalid image format detected. Only valid JPEG and PNG images are accepted."
                )
            img.load()
            img = ImageOps.exif_transpose(img)
            original_size = f"{img.width} x {img.height} px"
            original_mode = img.mode

            rgb_img = img.convert("RGB")
            resized_img = rgb_img.resize(IMG_SIZE, Image.BILINEAR)
            batch = np.asarray(resized_img, dtype=np.float32)[np.newaxis, ...]
            preview_uri = _encode_preview_data_uri(rgb_img)
            # Keep a bounded safe copy in memory for optional saving & Grad-CAM overlay
            safe_rgb = rgb_img.copy()
            safe_rgb.thumbnail((960, 960), Image.BILINEAR)
    except Image.DecompressionBombError as exc:
        raise ValueError("The uploaded image dimensions are too large to process safely.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "The uploaded file could not be read as a valid image. It may be corrupted or not an image."
        ) from exc

    metadata = {
        "filename": filename,
        "format": img_format,
        "original_size": original_size,
        "original_mode": original_mode,
        "model_input": f"{IMG_SIZE[0]} x {IMG_SIZE[1]} RGB",
    }
    return batch, preview_uri, metadata, safe_rgb


def _pil_to_png_data_uri(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _cleanup_user_temp_files(token):
    if not token or not token.isalnum():
        return
    for suffix in ("orig.png", "cam.png"):
        p = TEMP_UPLOADS_DIR / f"{token}_{suffix}"
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def _safe_report_file_path(rel_path):
    if not rel_path:
        return None
    base = REPORTS_STORAGE_DIR.resolve()
    target = (REPORTS_STORAGE_DIR / rel_path).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return target if target.is_file() else None


def predict_chest_xray(batch, orig_rgb_pil=None, with_gradcam=True):
    """Run inference on a raw float32 [0, 255] RGB batch and return class scores."""
    if _model is None:
        raise RuntimeError(_model_error or "Model is not loaded.")

    gradcam_pil = None
    with _predict_lock:
        if with_gradcam and orig_rgb_pil is not None:
            probs, gradcam_pil = predict_with_gradcam(_model, batch, orig_rgb_pil)
        else:
            probs = _model.predict(batch, verbose=0)[0]

    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (len(CLASS_LABELS),) or not np.all(np.isfinite(probs)):
        raise RuntimeError("Model returned an invalid probability vector.")

    pred_idx = int(np.argmax(probs))
    scores = [
        {
            "label": label,
            "probability": float(probs[i]),
            "percentage": f"{float(probs[i]) * 100:.2f}",
            "width_pct": round(float(probs[i]) * 100.0, 2),
            "is_top": i == pred_idx,
        }
        for i, label in enumerate(CLASS_LABELS)
    ]
    ai_exp = generate_ai_explanation(
        CLASS_LABELS[pred_idx],
        probs,
        CLASS_LABELS,
        gradcam_available=gradcam_pil is not None,
        model_name="DenseNet121",
    )
    return {
        "predicted_class": CLASS_LABELS[pred_idx],
        "confidence": f"{float(probs[pred_idx]) * 100:.2f}",
        "top_probability": float(probs[pred_idx]),
        "probs": [float(p) for p in probs],
        "scores": scores,
        "explanation": ai_exp["text"],
        "explanation_status": ai_exp["status"],
        "explanation_provider": ai_exp["provider"],
        "explanation_model": ai_exp["model"],
        "gradcam_pil": gradcam_pil,
        "gradcam_available": gradcam_pil is not None,
    }


def _save_report(
    user,
    metadata,
    result,
    patient_record_id=None,
    notes="",
    orig_rgb_pil=None,
    gradcam_pil=None,
    orig_src_path=None,
    cam_src_path=None,
):
    report_code = generate_report_code()
    report_dir = REPORTS_STORAGE_DIR / report_code
    report_dir.mkdir(parents=True, exist_ok=True)

    orig_rel = None
    cam_rel = None
    if orig_src_path and Path(orig_src_path).is_file():
        dst = report_dir / "original.png"
        shutil.copyfile(str(orig_src_path), str(dst))
        orig_rel = f"{report_code}/original.png"
    elif orig_rgb_pil is not None:
        dst = report_dir / "original.png"
        orig_rgb_pil.save(dst, format="PNG", optimize=True)
        orig_rel = f"{report_code}/original.png"

    if cam_src_path and Path(cam_src_path).is_file():
        dst = report_dir / "gradcam.png"
        shutil.copyfile(str(cam_src_path), str(dst))
        cam_rel = f"{report_code}/gradcam.png"
    elif gradcam_pil is not None:
        dst = report_dir / "gradcam.png"
        gradcam_pil.save(dst, format="PNG", optimize=True)
        cam_rel = f"{report_code}/gradcam.png"

    conn = get_connection(get_db_path(app))
    try:
        cur = conn.execute(
            """
            INSERT INTO reports (
                report_code, patient_record_id, uploaded_by_user_id, filename, image_format,
                original_size, model_name, predicted_class,
                covid_prob, normal_prob, pneumonia_prob, top_confidence,
                original_image_path, gradcam_image_path,
                explanation, explanation_status, explanation_provider, explanation_model,
                notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_code,
                patient_record_id,
                user["id"],
                metadata["filename"],
                metadata["format"],
                metadata["original_size"],
                "DenseNet121",
                result["predicted_class"],
                result["probs"][0],
                result["probs"][1],
                result["probs"][2],
                result["top_probability"],
                orig_rel,
                cam_rel,
                result.get("explanation", ""),
                result.get("explanation_status", "UNAVAILABLE"),
                result.get("explanation_provider", ""),
                result.get("explanation_model", ""),
                notes.strip()[:500],
                utc_now_iso(),
            ),
        )
        report_id = cur.lastrowid
        log_audit(
            conn,
            user["id"],
            "REPORT_CREATED",
            "report",
            report_id,
            f"code={report_code}, class={result['predicted_class']}, patient_record_id={patient_record_id}",
        )
        conn.commit()
        return report_id, report_code
    finally:
        conn.close()


def _render_index(
    result=None,
    preview_uri=None,
    metadata=None,
    error=None,
    saved_report_id=None,
    selected_patient_code="",
    status_code=200,
):
    return (
        render_template(
            "index.html",
            result=result,
            preview_uri=preview_uri,
            metadata=metadata,
            error=error,
            saved_report_id=saved_report_id,
            selected_patient_code=selected_patient_code,
            model_error=_model_error,
            max_upload_mb=MAX_UPLOAD_MB,
        ),
        status_code,
    )


def _redirect_for_role(user):
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))
    if user["role"] == "doctor":
        if user["approval_status"] == "APPROVED":
            return redirect(url_for("doctor_dashboard"))
        return redirect(url_for("doctor_status"))
    return redirect(url_for("patient_dashboard"))


def _is_next_url_allowed_for_user(next_url, user):
    if not is_safe_redirect_target(next_url):
        return False
    role = user["role"]
    if role == "admin":
        return next_url.startswith("/admin") or next_url.startswith("/reports/") or next_url == "/"
    if role == "doctor":
        if user.get("approval_status") != "APPROVED":
            return next_url.startswith("/doctor/status")
        return next_url.startswith("/doctor") or next_url.startswith("/reports/") or next_url.startswith("/chat") or next_url == "/"
    return next_url.startswith("/patient/") or next_url.startswith("/reports/") or next_url.startswith("/chat") or next_url == "/"


# -------------------- Error Handlers --------------------
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_exc):
    return _render_index(
        error=f"File is too large. Maximum allowed upload size is {MAX_UPLOAD_MB} MB.",
        status_code=413,
    )


@app.errorhandler(400)
def handle_bad_request(exc):
    return render_template("error.html", code=400, title="Bad Request", message=exc.description), 400


@app.errorhandler(403)
def handle_forbidden(exc):
    return render_template("error.html", code=403, title="Access Denied", message=exc.description), 403


@app.errorhandler(404)
def handle_not_found(_exc):
    return (
        render_template(
            "error.html",
            code=404,
            title="Page Not Found",
            message="The requested page could not be found.",
        ),
        404,
    )


@app.errorhandler(500)
def handle_server_error(_exc):
    return (
        render_template(
            "error.html",
            code=500,
            title="Server Error",
            message="An unexpected error occurred. Please try again later.",
        ),
        500,
    )


# -------------------- Main Prediction Route --------------------
@app.route("/", methods=["GET", "POST"])
def index():
    selected_patient_code = (request.args.get("patient_id") or "").strip().upper()

    if request.method == "GET":
        return _render_index(selected_patient_code=selected_patient_code)

    user = g.current_user
    if user is None:
        return redirect(url_for("login", next=url_for("index")))

    if not can_run_predictions(user):
        return _render_index(
            error=(
                "Your doctor account is not approved yet (current status: "
                f"{user['approval_status']}). Prediction access requires admin approval."
            ),
            status_code=403,
        )

    if _model is None:
        return _render_index(
            error=_model_error or "Prediction model is currently unavailable.",
            status_code=503,
        )

    # Resolve patient record linkage safely
    patient_record_id = None
    linked_patient_code = ""
    if user["role"] == "patient":
        patient_record_id = user["patient_record_id"]
        linked_patient_code = user["patient_code"] or ""
    elif is_approved_doctor(user) or user["role"] == "admin":
        form_pid = (request.form.get("patient_id") or "").strip().upper()
        if user["role"] == "doctor" and not form_pid:
            return _render_index(
                error="Patient ID is required when a doctor uploads an X-ray for analysis.",
                selected_patient_code="",
                status_code=400,
            )
        if form_pid:
            if not validate_patient_id(form_pid):
                return _render_index(
                    error="Invalid Patient ID format. Use 3-32 letters, numbers, hyphens, or underscores.",
                    selected_patient_code=form_pid,
                    status_code=400,
                )
            conn = get_connection(get_db_path(app))
            try:
                prow = conn.execute(
                    "SELECT id, patient_id FROM patients WHERE patient_id = ?",
                    (form_pid,),
                ).fetchone()
            finally:
                conn.close()
            if prow is None:
                return _render_index(
                    error=f"No registered patient found with Patient ID '{form_pid}'.",
                    selected_patient_code=form_pid,
                    status_code=404,
                )
            patient_record_id = prow["id"]
            linked_patient_code = prow["patient_id"]

    file_storage = request.files.get("xray_image")
    if file_storage is None:
        return _render_index(
            error="No file field was received. Please select an image.",
            selected_patient_code=linked_patient_code,
            status_code=400,
        )

    try:
        batch, preview_uri, metadata, safe_rgb = prepare_image(file_storage)
    except ValueError as exc:
        return _render_index(
            error=str(exc),
            selected_patient_code=linked_patient_code,
            status_code=400,
        )

    try:
        result = predict_chest_xray(batch, orig_rgb_pil=safe_rgb, with_gradcam=True)
    except Exception as exc:
        return _render_index(
            error=f"Prediction failed: {exc}",
            preview_uri=preview_uri,
            metadata=metadata,
            selected_patient_code=linked_patient_code,
            status_code=500,
        )

    saved_report_id, _ = _save_report(
        user,
        metadata,
        result,
        patient_record_id=patient_record_id,
        notes=request.form.get("notes", ""),
        orig_rgb_pil=safe_rgb,
        gradcam_pil=result.get("gradcam_pil"),
    )
    if linked_patient_code:
        metadata["patient_id"] = linked_patient_code

    return _render_index(
        result=result,
        preview_uri=preview_uri,
        metadata=metadata,
        saved_report_id=saved_report_id,
        selected_patient_code=linked_patient_code,
    )


# -------------------- Authentication Routes --------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if g.current_user is not None:
        return _redirect_for_role(g.current_user)

    error = None
    email_val = ""
    if request.method == "POST":
        email_val = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not validate_email(email_val) or not password:
            error = "Please enter a valid email address and password."
        else:
            conn = get_connection(get_db_path(app))
            try:
                user = conn.execute(
                    """
                    SELECT u.id, u.full_name, u.email, u.password_hash, u.role, u.is_active,
                           d.approval_status
                    FROM users u
                    LEFT JOIN doctors d ON d.user_id = u.id
                    WHERE u.email = ?
                    """,
                    (email_val,),
                ).fetchone()
                if user and check_password_hash(user["password_hash"], password):
                    if not user["is_active"]:
                        log_audit(conn, user["id"], "LOGIN_BLOCKED_DEACTIVATED", "user", user["id"])
                        conn.commit()
                        return (
                            render_template(
                                "login.html",
                                error="Your account has been deactivated by an administrator.",
                                email=email_val,
                                next_url=request.args.get("next", ""),
                            ),
                            403,
                        )
                    log_audit(conn, user["id"], "LOGIN_SUCCESS", "user", user["id"], f"role={user['role']}")
                    conn.commit()
                    session.clear()
                    session.permanent = True
                    session["user_id"] = user["id"]
                    get_or_create_csrf_token()

                    next_url = request.form.get("next") or request.args.get("next") or ""
                    if _is_next_url_allowed_for_user(next_url, dict(user)):
                        return redirect(next_url)
                    return _redirect_for_role(dict(user))
                log_audit(conn, user["id"] if user else None, "LOGIN_FAILED", "user", user["id"] if user else None, f"reason={'bad_password' if user else 'unknown_email'}")
                conn.commit()
                error = "Invalid email address or password."
            finally:
                conn.close()

    return (
        render_template(
            "login.html",
            error=error,
            email=email_val,
            next_url=request.args.get("next", ""),
        ),
        401 if error else 200,
    )


@app.route("/logout", methods=["POST"])
def logout():
    user = g.current_user
    pending = session.get("pending_report")
    if isinstance(pending, dict):
        _cleanup_user_temp_files(pending.get("token"))
    if user:
        conn = get_connection(get_db_path(app))
        try:
            log_audit(conn, user["id"], "LOGOUT", "user", user["id"])
            conn.commit()
        finally:
            conn.close()
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


def _get_or_create_reg_session_id(session_key="_reg_session_id"):
    reg_id = session.get(session_key)
    if not reg_id:
        reg_id = secrets.token_hex(24)
        session[session_key] = reg_id
    return reg_id


def _client_ip():
    return (request.remote_addr or "unknown").strip()


def _handle_send_email_otp(session_key):
    if g.current_user is not None:
        return jsonify({"ok": False, "error": "Already signed in."}), 403

    email_val = (request.form.get("email") or "").strip().lower()
    if not validate_email(email_val):
        return jsonify({"ok": False, "error": "Please enter a valid email address."}), 400

    reg_session_id = _get_or_create_reg_session_id(session_key)
    conn = get_connection(get_db_path(app))
    try:
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email_val,)).fetchone():
            return (
                jsonify({"ok": False, "error": "An account with this email address is already registered."}),
                409,
            )
        res = issue_otp(conn, reg_session_id, "email", email_val, _client_ip())
        status_code = res.pop("status_code", 200 if res.get("ok") else 400)
        return jsonify(res), status_code
    finally:
        conn.close()


def _handle_verify_email_otp(session_key):
    if g.current_user is not None:
        return jsonify({"ok": False, "error": "Already signed in."}), 403

    email_val = (request.form.get("email") or "").strip().lower()
    otp_code = (request.form.get("otp") or "").strip()
    if not validate_email(email_val):
        return jsonify({"ok": False, "error": "Please enter a valid email address."}), 400

    reg_session_id = _get_or_create_reg_session_id(session_key)
    conn = get_connection(get_db_path(app))
    try:
        res = verify_otp(conn, reg_session_id, "email", email_val, otp_code, _client_ip())
        status_code = res.pop("status_code", 200 if res.get("ok") else 400)
        return jsonify(res), status_code
    finally:
        conn.close()


def _handle_check_phone(session_key=None):
    """Free local mobile number format and cross-role duplicate check (no SMS sent)."""
    if g.current_user is not None:
        return jsonify({"ok": False, "error": "Already signed in."}), 403

    raw_phone = (request.form.get("phone_number") or "").strip()
    region = normalize_phone_region(request.form.get("phone_region"))
    phone_e164, phone_err = validate_and_normalize_phone(raw_phone, default_region=region)
    if phone_err:
        if session_key:
            session.pop(session_key, None)
        return jsonify({"ok": False, "duplicate": False, "error": phone_err}), 400

    conn = get_connection(get_db_path(app))
    try:
        exists = conn.execute(
            "SELECT 1 FROM users WHERE phone_number = ?", (phone_e164,)
        ).fetchone()
    finally:
        conn.close()

    if exists:
        if session_key:
            session.pop(session_key, None)
        return (
            jsonify(
                {
                    "ok": False,
                    "duplicate": True,
                    "normalized_phone": phone_e164,
                    "error": "An account with this mobile number is already registered.",
                }
            ),
            409,
        )

    if session_key:
        # Format-check cache only (NOT SMS ownership verification; phone_verified stays 0).
        session[session_key] = phone_e164

    return jsonify(
        {
            "ok": True,
            "duplicate": False,
            "normalized_phone": phone_e164,
            "sms_verified": False,
            "message": "",
        }
    )


@app.route("/register/patient/send-email-otp", methods=["POST"])
def send_patient_email_otp():
    return _handle_send_email_otp("_reg_session_id")


@app.route("/register/patient/verify-email-otp", methods=["POST"])
def verify_patient_email_otp():
    return _handle_verify_email_otp("_reg_session_id")


@app.route("/register/patient/check-phone", methods=["POST"])
def check_patient_phone():
    return _handle_check_phone("_patient_checked_phone")


@app.route("/register/patient/check-patient-id", methods=["POST"])
def check_patient_id_availability():
    """Read-only format and uniqueness check for Patient ID during registration."""
    if g.current_user is not None:
        return jsonify({"ok": False, "error": "Already signed in."}), 403

    pid = (request.form.get("patient_id") or "").strip().upper()
    if not validate_patient_id(pid):
        return (
            jsonify(
                {
                    "ok": False,
                    "duplicate": False,
                    "error": "Patient ID must be 3-32 characters (letters, numbers, hyphens, or underscores).",
                }
            ),
            400,
        )

    conn = get_connection(get_db_path(app))
    try:
        exists = conn.execute(
            "SELECT 1 FROM patients WHERE patient_id = ?", (pid,)
        ).fetchone()
    finally:
        conn.close()

    if exists:
        return (
            jsonify(
                {
                    "ok": False,
                    "duplicate": True,
                    "normalized_patient_id": pid,
                    "error": f"Patient ID '{pid}' is already registered. Please enter a unique Patient ID.",
                }
            ),
            409,
        )

    return jsonify({"ok": True, "duplicate": False, "normalized_patient_id": pid})


@app.route("/register/doctor/send-email-otp", methods=["POST"])
def send_doctor_email_otp():
    return _handle_send_email_otp("_doc_reg_session_id")


@app.route("/register/doctor/verify-email-otp", methods=["POST"])
def verify_doctor_email_otp():
    return _handle_verify_email_otp("_doc_reg_session_id")


@app.route("/register/doctor/check-phone", methods=["POST"])
def check_doctor_phone():
    return _handle_check_phone()


@app.route("/register/patient", methods=["GET", "POST"])
def register_patient():
    if g.current_user is not None:
        return _redirect_for_role(g.current_user)

    reg_session_id = _get_or_create_reg_session_id()
    provider_status = get_provider_status()
    form_data = {
        "full_name": "",
        "email": "",
        "patient_id": "",
        "phone_number": "",
        "phone_region": "IN",
    }
    error = None

    if request.method == "POST":
        form_data = {
            "full_name": (request.form.get("full_name") or "").strip(),
            "email": (request.form.get("email") or "").strip().lower(),
            "patient_id": (request.form.get("patient_id") or "").strip().upper(),
            "phone_number": (request.form.get("phone_number") or request.form.get("contact_details") or "").strip(),
            "phone_region": normalize_phone_region(request.form.get("phone_region")),
        }
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""

        phone_e164, phone_err = validate_and_normalize_phone(
            form_data["phone_number"], default_region=form_data["phone_region"]
        )

        if len(form_data["full_name"]) < 2:
            error = "Full name must be at least 2 characters."
        elif not validate_email(form_data["email"]):
            error = "Please enter a valid email address."
        elif not validate_patient_id(form_data["patient_id"]):
            error = "Patient ID must be 3-32 characters (letters, numbers, hyphens, or underscores)."
        elif phone_err:
            error = phone_err
        else:
            error = validate_password(password, confirm)

        if not error:
            conn = get_connection(get_db_path(app))
            try:
                email_ver_id = get_valid_verification_id(conn, reg_session_id, "email", form_data["email"])

                if not email_ver_id:
                    error = "Please verify your email address using the OTP code before creating your account."
                elif conn.execute("SELECT 1 FROM users WHERE email = ?", (form_data["email"],)).fetchone():
                    error = "An account with this email address is already registered."
                elif conn.execute("SELECT 1 FROM users WHERE phone_number = ?", (phone_e164,)).fetchone():
                    error = "An account with this mobile number is already registered."
                elif conn.execute(
                    "SELECT 1 FROM patients WHERE patient_id = ?", (form_data["patient_id"],)
                ).fetchone():
                    error = f"Patient ID '{form_data['patient_id']}' is already registered. Please enter a unique Patient ID."
                else:
                    now = utc_now_iso()
                    pw_hash = generate_password_hash(password)
                    # phone_verified MUST remain 0 because only free format validation is performed.
                    cur = conn.execute(
                        """
                        INSERT INTO users (
                            full_name, email, password_hash, role, contact_details,
                            phone_number, email_verified, phone_verified,
                            email_verified_at, phone_verified_at, created_at
                        )
                        VALUES (?, ?, ?, 'patient', ?, ?, 1, 0, ?, NULL, ?)
                        """,
                        (
                            form_data["full_name"],
                            form_data["email"],
                            pw_hash,
                            phone_e164,
                            phone_e164,
                            now,
                            now,
                        ),
                    )
                    user_id = cur.lastrowid
                    conn.execute(
                        """
                        INSERT INTO patients (user_id, patient_id, created_at)
                        VALUES (?, ?, ?)
                        """,
                        (user_id, form_data["patient_id"], now),
                    )
                    consume_verification(conn, email_ver_id)
                    log_audit(
                        conn,
                        user_id,
                        "PATIENT_REGISTERED",
                        "patient",
                        user_id,
                        f"patient_id={form_data['patient_id']};email_verified=1;phone_verified=0;phone_format_validated=1",
                    )
                    conn.commit()
                    session.pop("_reg_session_id", None)
                    session.pop("_patient_checked_phone", None)
                    flash("Patient account created successfully with verified email. Please sign in.", "success")
                    return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                conn.rollback()
                error = "Email, mobile number, or Patient ID is already registered."
            finally:
                conn.close()

    checked_phone = session.get("_patient_checked_phone") or ""
    if checked_phone and not form_data["phone_number"]:
        form_data["phone_number"] = checked_phone

    # Determine whether the current phone input matches the session's format-checked E.164 value
    phone_checked_ok = False
    if checked_phone and form_data["phone_number"]:
        norm_now, norm_err = validate_and_normalize_phone(
            form_data["phone_number"], default_region=form_data["phone_region"]
        )
        if not norm_err and norm_now == checked_phone:
            phone_checked_ok = True
            form_data["phone_number"] = norm_now

    conn = get_connection(get_db_path(app))
    try:
        verified_email = get_active_verified_target(conn, reg_session_id, "email")
        pid_initial_ok = False
        if form_data["patient_id"] and validate_patient_id(form_data["patient_id"]):
            pid_initial_ok = (
                conn.execute(
                    "SELECT 1 FROM patients WHERE patient_id = ?", (form_data["patient_id"],)
                ).fetchone()
                is None
            )
    finally:
        conn.close()

    if verified_email and not form_data["email"]:
        form_data["email"] = verified_email

    email_ok = bool(
        verified_email
        and form_data["email"]
        and form_data["email"].lower() == verified_email.lower()
    )

    return (
        render_template(
            "register_patient.html",
            form_data=form_data,
            error=error,
            provider_status=provider_status,
            verified_email=verified_email or "",
            email_ok=email_ok,
            checked_phone=checked_phone if phone_checked_ok else "",
            phone_checked_ok=phone_checked_ok,
            pid_initial_ok=pid_initial_ok,
            phone_regions=SUPPORTED_PHONE_REGIONS,
        ),
        400 if error else 200,
    )


@app.route("/register/doctor", methods=["GET", "POST"])
def register_doctor():
    if g.current_user is not None:
        return _redirect_for_role(g.current_user)

    reg_session_id = _get_or_create_reg_session_id("_doc_reg_session_id")
    provider_status = get_provider_status()
    form_data = {
        "full_name": "",
        "email": "",
        "qualification": "",
        "registration_number": "",
        "phone_number": "",
        "phone_region": "IN",
    }
    error = None

    if request.method == "POST":
        form_data = {
            "full_name": (request.form.get("full_name") or "").strip(),
            "email": (request.form.get("email") or "").strip().lower(),
            "qualification": (request.form.get("qualification") or "").strip(),
            "registration_number": (request.form.get("registration_number") or "").strip().upper(),
            "phone_number": (request.form.get("phone_number") or request.form.get("contact_details") or "").strip(),
            "phone_region": normalize_phone_region(request.form.get("phone_region")),
        }
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""

        phone_e164, phone_err = validate_and_normalize_phone(
            form_data["phone_number"], default_region=form_data["phone_region"]
        )

        if len(form_data["full_name"]) < 2:
            error = "Full name must be at least 2 characters."
        elif not validate_email(form_data["email"]):
            error = "Please enter a valid email address."
        elif len(form_data["qualification"]) < 2:
            error = "Please enter your medical qualification."
        elif not validate_reg_number(form_data["registration_number"]):
            error = "Registration number must be 3-40 characters (letters, numbers, '/', '-', '_')."
        elif phone_err:
            error = phone_err
        else:
            error = validate_password(password, confirm)

        if not error:
            conn = get_connection(get_db_path(app))
            try:
                email_ver_id = get_valid_verification_id(conn, reg_session_id, "email", form_data["email"])

                if not email_ver_id:
                    error = "Please verify your email address using the OTP code before submitting your registration."
                elif conn.execute("SELECT 1 FROM users WHERE email = ?", (form_data["email"],)).fetchone():
                    error = "An account with this email address is already registered."
                elif conn.execute("SELECT 1 FROM users WHERE phone_number = ?", (phone_e164,)).fetchone():
                    error = "An account with this mobile number is already registered."
                elif conn.execute(
                    "SELECT 1 FROM doctors WHERE registration_number = ?",
                    (form_data["registration_number"],),
                ).fetchone():
                    error = f"Registration number '{form_data['registration_number']}' is already registered."
                else:
                    now = utc_now_iso()
                    pw_hash = generate_password_hash(password)
                    # phone_verified MUST remain 0 because only free format validation is performed.
                    cur = conn.execute(
                        """
                        INSERT INTO users (
                            full_name, email, password_hash, role, contact_details,
                            phone_number, email_verified, phone_verified,
                            email_verified_at, phone_verified_at, created_at
                        )
                        VALUES (?, ?, ?, 'doctor', ?, ?, 1, 0, ?, NULL, ?)
                        """,
                        (
                            form_data["full_name"],
                            form_data["email"],
                            pw_hash,
                            phone_e164,
                            phone_e164,
                            now,
                            now,
                        ),
                    )
                    user_id = cur.lastrowid
                    conn.execute(
                        """
                        INSERT INTO doctors (user_id, qualification, registration_number, approval_status, created_at)
                        VALUES (?, ?, ?, 'PENDING', ?)
                        """,
                        (user_id, form_data["qualification"], form_data["registration_number"], now),
                    )
                    consume_verification(conn, email_ver_id)
                    log_audit(
                        conn,
                        user_id,
                        "DOCTOR_REGISTERED_PENDING",
                        "doctor",
                        user_id,
                        f"reg={form_data['registration_number']};email_verified=1;phone_verified=0;phone_format_validated=1",
                    )
                    conn.commit()
                    session.clear()
                    session.permanent = True
                    session["user_id"] = user_id
                    get_or_create_csrf_token()
                    flash(
                        "Doctor registration submitted with PENDING status. An admin must approve your account before you can access patient records or predictions.",
                        "info",
                    )
                    return redirect(url_for("doctor_status"))
            except sqlite3.IntegrityError:
                conn.rollback()
                error = "Email, mobile number, or registration number is already registered."
            finally:
                conn.close()

    conn = get_connection(get_db_path(app))
    try:
        verified_email = get_active_verified_target(conn, reg_session_id, "email")
    finally:
        conn.close()

    if verified_email and not form_data["email"]:
        form_data["email"] = verified_email

    email_ok = bool(
        verified_email
        and form_data["email"]
        and form_data["email"].lower() == verified_email.lower()
    )

    return (
        render_template(
            "register_doctor.html",
            form_data=form_data,
            error=error,
            provider_status=provider_status,
            verified_email=verified_email or "",
            email_ok=email_ok,
            phone_regions=SUPPORTED_PHONE_REGIONS,
        ),
        400 if error else 200,
    )


# -------------------- Patient Routes --------------------
def _get_patient_reports(patient_record_id):
    conn = get_connection(get_db_path(app))
    try:
        rows = conn.execute(
            """
            SELECT r.id, r.report_code, r.filename, r.model_name, r.predicted_class,
                   r.covid_prob, r.normal_prob, r.pneumonia_prob,
                   r.top_confidence, r.original_image_path, r.gradcam_image_path,
                   r.explanation, r.notes, r.created_at,
                   u.full_name AS uploaded_by_name, u.role AS uploaded_by_role
            FROM reports r
            JOIN users u ON u.id = r.uploaded_by_user_id
            WHERE r.patient_record_id = ?
            ORDER BY r.id DESC
            """,
            (patient_record_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _format_pending_for_template(pending):
    if not isinstance(pending, dict):
        return None
    if pending.get("owner_user_id") != g.current_user["id"]:
        return None
    probs = pending.get("probs", [])
    if len(probs) != len(CLASS_LABELS):
        return None
    pred_idx = int(np.argmax(probs))
    scores = [
        {
            "label": label,
            "probability": float(probs[i]),
            "percentage": f"{float(probs[i]) * 100:.2f}",
            "width_pct": round(float(probs[i]) * 100.0, 2),
            "is_top": i == pred_idx,
        }
        for i, label in enumerate(CLASS_LABELS)
    ]
    return {
        "predicted_class": pending["predicted_class"],
        "confidence": f"{float(pending['top_probability']) * 100:.2f}",
        "scores": scores,
        "explanation": pending["explanation"],
        "explanation_status": pending.get("explanation_status", "UNAVAILABLE"),
        "explanation_provider": pending.get("explanation_provider", ""),
        "explanation_model": pending.get("explanation_model", ""),
        "gradcam_available": bool(pending.get("has_gradcam")),
        "metadata": pending["metadata"],
        "timestamp": pending["timestamp"],
    }


def _fetch_authorized_report(report_id):
    user = g.current_user
    if user["role"] == "doctor" and user["approval_status"] != "APPROVED":
        abort(403, description="Doctor account approval is required to view reports.")

    conn = get_connection(get_db_path(app))
    try:
        row = conn.execute(
            """
            SELECT r.*,
                   p.patient_id AS patient_code,
                   pu.full_name AS patient_name,
                   pu.contact_details AS patient_contact,
                   uu.full_name AS uploaded_by_name,
                   uu.role AS uploaded_by_role
            FROM reports r
            LEFT JOIN patients p ON p.id = r.patient_record_id
            LEFT JOIN users pu ON pu.id = p.user_id
            JOIN users uu ON uu.id = r.uploaded_by_user_id
            WHERE r.id = ?
            """,
            (report_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        abort(404, description="Report not found.")

    if user["role"] == "patient" and row["patient_record_id"] != user["patient_record_id"]:
        abort(403, description="Patients can only access their own reports.")
    if user["role"] == "doctor" and row["patient_record_id"] is None and row["uploaded_by_user_id"] != user["id"]:
        abort(403, description="You do not have permission to access this report.")

    return dict(row)


@app.route("/patient/dashboard", methods=["GET", "POST"])
@role_required("patient")
def patient_dashboard():
    user = g.current_user
    error = None
    status_code = 200

    if request.method == "POST":
        if _model is None:
            error = _model_error or "Prediction model is currently unavailable."
            status_code = 503
        else:
            file_storage = request.files.get("xray_image")
            if file_storage is None:
                error = "No image file was received. Please select an X-ray image."
                status_code = 400
            else:
                try:
                    batch, _preview_uri, metadata, safe_rgb = prepare_image(file_storage)
                except ValueError as exc:
                    error = str(exc)
                    status_code = 400
                else:
                    try:
                        result = predict_chest_xray(batch, orig_rgb_pil=safe_rgb, with_gradcam=True)
                    except Exception as exc:
                        error = f"Prediction failed: {exc}"
                        status_code = 500
                    else:
                        # Replace any previous unsaved pending upload for this session
                        old_pending = session.pop("pending_report", None)
                        if isinstance(old_pending, dict):
                            _cleanup_user_temp_files(old_pending.get("token"))

                        TEMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                        token = secrets.token_hex(16)
                        orig_tmp = TEMP_UPLOADS_DIR / f"{token}_orig.png"
                        safe_rgb.save(orig_tmp, format="PNG", optimize=True)

                        has_gradcam = result.get("gradcam_pil") is not None
                        if has_gradcam:
                            cam_tmp = TEMP_UPLOADS_DIR / f"{token}_cam.png"
                            result["gradcam_pil"].save(cam_tmp, format="PNG", optimize=True)

                        session["pending_report"] = {
                            "token": token,
                            "owner_user_id": user["id"],
                            "predicted_class": result["predicted_class"],
                            "top_probability": result["top_probability"],
                            "probs": result["probs"],
                            "explanation": result["explanation"],
                            "explanation_status": result["explanation_status"],
                            "explanation_provider": result["explanation_provider"],
                            "explanation_model": result["explanation_model"],
                            "has_gradcam": has_gradcam,
                            "metadata": metadata,
                            "timestamp": utc_now_iso(),
                        }

    pending_view = _format_pending_for_template(session.get("pending_report"))
    reports = _get_patient_reports(user["patient_record_id"])
    return (
        render_template(
            "patient_dashboard.html",
            pending=pending_view,
            reports=reports,
            error=error,
            max_upload_mb=MAX_UPLOAD_MB,
            model_error=_model_error,
        ),
        status_code,
    )


@app.route("/patient/pending-image/<kind>")
@role_required("patient")
def patient_pending_image(kind):
    if kind not in ("original", "gradcam"):
        abort(404)
    pending = session.get("pending_report")
    if not isinstance(pending, dict) or pending.get("owner_user_id") != g.current_user["id"]:
        abort(404)
    token = pending.get("token", "")
    if not token or not token.isalnum():
        abort(404)
    suffix = "orig.png" if kind == "original" else "cam.png"
    target = (TEMP_UPLOADS_DIR / f"{token}_{suffix}").resolve()
    try:
        target.relative_to(TEMP_UPLOADS_DIR.resolve())
    except ValueError:
        abort(403)
    if not target.is_file():
        abort(404)
    return send_file(io.BytesIO(target.read_bytes()), mimetype="image/png")


@app.route("/patient/reports/save", methods=["POST"])
@role_required("patient")
def patient_save_report():
    user = g.current_user
    pending = session.get("pending_report")
    if not isinstance(pending, dict) or pending.get("owner_user_id") != user["id"]:
        flash("No pending prediction to save. Please upload and predict an X-ray first.", "error")
        return redirect(url_for("patient_dashboard"))

    token = pending.get("token", "")
    orig_tmp = TEMP_UPLOADS_DIR / f"{token}_orig.png" if token.isalnum() else None
    cam_tmp = TEMP_UPLOADS_DIR / f"{token}_cam.png" if (token.isalnum() and pending.get("has_gradcam")) else None

    result_payload = {
        "predicted_class": pending["predicted_class"],
        "top_probability": pending["top_probability"],
        "probs": pending["probs"],
        "explanation": pending["explanation"],
        "explanation_status": pending.get("explanation_status", "UNAVAILABLE"),
        "explanation_provider": pending.get("explanation_provider", ""),
        "explanation_model": pending.get("explanation_model", ""),
    }
    report_id, report_code = _save_report(
        user,
        pending["metadata"],
        result_payload,
        patient_record_id=user["patient_record_id"],
        notes=request.form.get("notes", ""),
        orig_src_path=orig_tmp if (orig_tmp and orig_tmp.is_file()) else None,
        cam_src_path=cam_tmp if (cam_tmp and cam_tmp.is_file()) else None,
    )
    session.pop("pending_report", None)
    _cleanup_user_temp_files(token)
    flash(f"Report {report_code} saved successfully to your Patient ID ({user['patient_code']}).", "success")
    return redirect(url_for("view_report", report_id=report_id))


@app.route("/patient/reports")
@role_required("patient")
def patient_reports():
    reports = _get_patient_reports(g.current_user["patient_record_id"])
    return render_template("patient_reports.html", reports=reports)


@app.route("/reports/<int:report_id>")
@login_required
def view_report(report_id):
    report = _fetch_authorized_report(report_id)
    has_original = _safe_report_file_path(report.get("original_image_path")) is not None
    has_gradcam = _safe_report_file_path(report.get("gradcam_image_path")) is not None
    return render_template(
        "report_detail.html",
        report=report,
        has_original=has_original,
        has_gradcam=has_gradcam,
    )


@app.route("/reports/<int:report_id>/image/<kind>")
@login_required
def report_image(report_id, kind):
    if kind not in ("original", "gradcam"):
        abort(404)
    report = _fetch_authorized_report(report_id)
    rel = report.get("original_image_path") if kind == "original" else report.get("gradcam_image_path")
    target = _safe_report_file_path(rel)
    if target is None:
        abort(404)
    return send_file(io.BytesIO(target.read_bytes()), mimetype="image/png")


@app.route("/patient/pending-translate", methods=["POST"])
@role_required("patient")
def translate_pending_explanation():
    pending = session.get("pending_report")
    if not isinstance(pending, dict):
        return jsonify({"ok": False, "error": "No active prediction explanation found to translate."}), 404
    if pending.get("explanation_status") != "GENERATED" or not (pending.get("explanation") or "").strip():
        return jsonify({"ok": False, "error": "No generated English explanation is available to translate."}), 400

    lang = (request.form.get("language") or "").strip().lower()
    if lang not in SUPPORTED_EXPLANATION_LANGUAGES:
        return jsonify({"ok": False, "error": "Unsupported language selected."}), 400

    res = translate_explanation(pending["explanation"], lang)
    if res["status"] != "GENERATED":
        http_code = 503 if res["status"] == "UNAVAILABLE" else 502
        return jsonify({"ok": False, "error": res["text"], "language": lang}), http_code

    return jsonify(
        {
            "ok": True,
            "language": lang,
            "language_name": res["language_name"],
            "html": str(render_safe_markdown(res["text"])),
        }
    )


@app.route("/reports/<int:report_id>/translate", methods=["POST"])
@login_required
def translate_report_explanation(report_id):
    report = _fetch_authorized_report(report_id)
    if report.get("explanation_status") != "GENERATED" or not (report.get("explanation") or "").strip():
        return jsonify({"ok": False, "error": "No generated English explanation is available to translate for this report."}), 400

    lang = (request.form.get("language") or "").strip().lower()
    if lang not in SUPPORTED_EXPLANATION_LANGUAGES:
        return jsonify({"ok": False, "error": "Unsupported language selected."}), 400

    res = translate_explanation(report["explanation"], lang)
    if res["status"] != "GENERATED":
        http_code = 503 if res["status"] == "UNAVAILABLE" else 502
        return jsonify({"ok": False, "error": res["text"], "language": lang}), http_code

    return jsonify(
        {
            "ok": True,
            "language": lang,
            "language_name": res["language_name"],
            "html": str(render_safe_markdown(res["text"])),
        }
    )


@app.route("/reports/<int:report_id>/pdf")
@login_required
def download_report_pdf(report_id):
    report = _fetch_authorized_report(report_id)
    orig_path = _safe_report_file_path(report.get("original_image_path"))
    cam_path = _safe_report_file_path(report.get("gradcam_image_path"))

    orig_pil = Image.open(orig_path).convert("RGB") if orig_path else None
    cam_pil = Image.open(cam_path).convert("RGB") if cam_path else None
    try:
        pdf_bytes = render_report_pdf_bytes(report, original_pil=orig_pil, gradcam_pil=cam_pil)
    finally:
        if orig_pil is not None:
            orig_pil.close()
        if cam_pil is not None:
            cam_pil.close()

    code = report.get("report_code") or f"RPT_{report['id']}"
    safe_name = secure_filename(f"ChestXray_Report_{code}.pdf") or "report.pdf"
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=safe_name,
    )


# -------------------- Doctor Routes --------------------
@app.route("/doctor/status")
@role_required("doctor")
def doctor_status():
    if g.current_user["approval_status"] == "APPROVED":
        return redirect(url_for("doctor_dashboard"))
    return render_template("doctor_status.html")


@app.route("/doctor")
@approved_doctor_required
def doctor_dashboard():
    query_pid = (request.args.get("patient_id") or "").strip().upper()
    search_q = (request.args.get("q") or "").strip()
    patient = None
    reports = []
    search_error = None
    doctor_upload_count = 0

    conn = get_connection(get_db_path(app))
    try:
        doctor_upload_count = conn.execute(
            "SELECT COUNT(*) FROM reports WHERE uploaded_by_user_id = ?",
            (g.current_user["id"],),
        ).fetchone()[0]

        # Directory of registered patients (filtered by search_q if provided)
        if search_q:
            like = f"%{search_q}%"
            all_patients = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT p.id, p.patient_id, p.created_at,
                           u.full_name, u.contact_details,
                           COUNT(r.id) AS report_count
                    FROM patients p
                    JOIN users u ON u.id = p.user_id
                    LEFT JOIN reports r ON r.patient_record_id = p.id
                    WHERE p.patient_id LIKE ? COLLATE NOCASE OR u.full_name LIKE ? COLLATE NOCASE
                    GROUP BY p.id
                    ORDER BY p.id DESC
                    """,
                    (like, like),
                ).fetchall()
            ]
        else:
            all_patients = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT p.id, p.patient_id, p.created_at,
                           u.full_name, u.contact_details,
                           COUNT(r.id) AS report_count
                    FROM patients p
                    JOIN users u ON u.id = p.user_id
                    LEFT JOIN reports r ON r.patient_record_id = p.id
                    GROUP BY p.id
                    ORDER BY p.id DESC
                    """
                ).fetchall()
            ]

        if query_pid:
            if not validate_patient_id(query_pid):
                search_error = "Invalid Patient ID format. Use 3-32 letters, numbers, hyphens, or underscores."
            else:
                prow = conn.execute(
                    """
                    SELECT p.id, p.patient_id, p.created_at,
                           u.full_name, u.email, u.contact_details
                    FROM patients p
                    JOIN users u ON u.id = p.user_id
                    WHERE p.patient_id = ?
                    """,
                    (query_pid,),
                ).fetchone()
                if prow is None:
                    search_error = f"Patient not found for Patient ID '{query_pid}'."
                else:
                    patient = dict(prow)
                    rrows = conn.execute(
                        """
                        SELECT r.id, r.report_code, r.filename, r.model_name, r.predicted_class,
                               r.covid_prob, r.normal_prob, r.pneumonia_prob,
                               r.top_confidence, r.created_at,
                               uu.full_name AS uploaded_by_name, uu.role AS uploaded_by_role
                        FROM reports r
                        JOIN users uu ON uu.id = r.uploaded_by_user_id
                        WHERE r.patient_record_id = ?
                        ORDER BY r.id DESC
                        """,
                        (patient["id"],),
                    ).fetchall()
                    reports = [dict(r) for r in rrows]
                    log_audit(
                        conn,
                        g.current_user["id"],
                        "DOCTOR_PATIENT_LOOKUP",
                        "patient",
                        patient["id"],
                        f"patient_id={patient['patient_id']}",
                    )
                    conn.commit()
    finally:
        conn.close()

    return render_template(
        "doctor_dashboard.html",
        query_pid=query_pid,
        search_q=search_q,
        all_patients=all_patients,
        patient=patient,
        reports=reports,
        search_error=search_error,
        doctor_upload_count=doctor_upload_count,
        max_upload_mb=MAX_UPLOAD_MB,
    )


@app.route("/doctor/analyze", methods=["POST"])
@role_required("doctor")
def doctor_analyze_for_patient():
    user = g.current_user
    if user["approval_status"] != "APPROVED":
        abort(
            403,
            description=(
                f"Your doctor account status is {user['approval_status']}. "
                "Administrator approval is required to analyze patient X-rays."
            ),
        )

    patient_id_input = (request.form.get("patient_id") or "").strip().upper()
    if not patient_id_input:
        flash("Patient ID is required to upload an X-ray for a patient.", "error")
        return redirect(url_for("doctor_dashboard")), 400
    if not validate_patient_id(patient_id_input):
        flash("Invalid Patient ID format. Use 3-32 letters, numbers, hyphens, or underscores.", "error")
        return redirect(url_for("doctor_dashboard")), 400

    conn = get_connection(get_db_path(app))
    try:
        prow = conn.execute(
            "SELECT id, patient_id FROM patients WHERE patient_id = ?",
            (patient_id_input,),
        ).fetchone()
    finally:
        conn.close()

    if prow is None:
        flash(f"No registered patient found with Patient ID '{patient_id_input}'.", "error")
        return redirect(url_for("doctor_dashboard", patient_id=patient_id_input)), 404

    if _model is None:
        flash(_model_error or "Prediction model is currently unavailable.", "error")
        return redirect(url_for("doctor_dashboard", patient_id=prow["patient_id"])), 503

    file_storage = request.files.get("xray_image")
    if file_storage is None:
        flash("No image file was received. Please select a chest X-ray image.", "error")
        return redirect(url_for("doctor_dashboard", patient_id=prow["patient_id"])), 400

    try:
        batch, _preview_uri, metadata, safe_rgb = prepare_image(file_storage)
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("doctor_dashboard", patient_id=prow["patient_id"])), 400

    try:
        result = predict_chest_xray(batch, orig_rgb_pil=safe_rgb, with_gradcam=True)
    except Exception as exc:
        flash(f"Prediction failed: {exc}", "error")
        return redirect(url_for("doctor_dashboard", patient_id=prow["patient_id"])), 500

    report_id, report_code = _save_report(
        user,
        metadata,
        result,
        patient_record_id=prow["id"],
        notes=request.form.get("notes", ""),
        orig_rgb_pil=safe_rgb,
        gradcam_pil=result.get("gradcam_pil"),
    )
    flash(
        f"Report {report_code} created and linked to Patient ID {prow['patient_id']}.",
        "success",
    )
    return redirect(url_for("view_report", report_id=report_id))


# -------------------- Admin Routes --------------------
@app.route("/admin")
@role_required("admin")
def admin_dashboard():
    search_q = (request.args.get("q") or "").strip()
    status_filter = (request.args.get("doctor_status") or "").strip().upper()
    if status_filter not in ("", "PENDING", "APPROVED", "REJECTED"):
        status_filter = ""

    conn = get_connection(get_db_path(app))
    try:
        counts = {
            "patients": conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0],
            "doctors_total": conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0],
            "doctors_pending": conn.execute(
                "SELECT COUNT(*) FROM doctors WHERE approval_status = 'PENDING'"
            ).fetchone()[0],
            "doctors_approved": conn.execute(
                "SELECT COUNT(*) FROM doctors WHERE approval_status = 'APPROVED'"
            ).fetchone()[0],
            "doctors_rejected": conn.execute(
                "SELECT COUNT(*) FROM doctors WHERE approval_status = 'REJECTED'"
            ).fetchone()[0],
            "reports": conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0],
        }

        doc_clauses = []
        doc_params = []
        if status_filter:
            doc_clauses.append("d.approval_status = ?")
            doc_params.append(status_filter)
        if search_q:
            like = f"%{search_q}%"
            doc_clauses.append(
                "(u.full_name LIKE ? COLLATE NOCASE OR u.email LIKE ? COLLATE NOCASE "
                "OR d.registration_number LIKE ? COLLATE NOCASE)"
            )
            doc_params.extend([like, like, like])
        doc_where = ("WHERE " + " AND ".join(doc_clauses)) if doc_clauses else ""

        doctors = conn.execute(
            f"""
            SELECT d.id, d.user_id, d.qualification, d.registration_number,
                   d.approval_status, d.reviewed_at, d.created_at,
                   u.full_name, u.email, u.contact_details, u.is_active,
                   ru.full_name AS reviewed_by_name
            FROM doctors d
            JOIN users u ON u.id = d.user_id
            LEFT JOIN users ru ON ru.id = d.reviewed_by
            {doc_where}
            ORDER BY
              CASE d.approval_status WHEN 'PENDING' THEN 0 WHEN 'APPROVED' THEN 1 ELSE 2 END,
              d.id DESC
            """,
            doc_params,
        ).fetchall()

        pat_where = ""
        pat_params = []
        if search_q:
            like = f"%{search_q}%"
            pat_where = (
                "WHERE u.full_name LIKE ? COLLATE NOCASE OR u.email LIKE ? COLLATE NOCASE "
                "OR p.patient_id LIKE ? COLLATE NOCASE"
            )
            pat_params = [like, like, like]

        patients = conn.execute(
            f"""
            SELECT p.id, p.user_id, p.patient_id, p.created_at,
                   u.full_name, u.email, u.contact_details, u.is_active,
                   COUNT(r.id) AS report_count
            FROM patients p
            JOIN users u ON u.id = p.user_id
            LEFT JOIN reports r ON r.patient_record_id = p.id
            {pat_where}
            GROUP BY p.id
            ORDER BY p.id DESC
            """,
            pat_params,
        ).fetchall()

        logs = conn.execute(
            """
            SELECT a.action, a.target_type, a.target_id, a.details, a.created_at,
                   u.email AS actor_email
            FROM audit_logs a
            LEFT JOIN users u ON u.id = a.actor_user_id
            ORDER BY a.id DESC
            LIMIT 25
            """
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "admin_dashboard.html",
        counts=counts,
        doctors=[dict(d) for d in doctors],
        patients=[dict(p) for p in patients],
        logs=[dict(l) for l in logs],
        search_q=search_q,
        status_filter=status_filter,
    )


@app.route("/admin/doctors/<int:doctor_id>")
@role_required("admin")
def admin_doctor_detail(doctor_id):
    conn = get_connection(get_db_path(app))
    try:
        doc = conn.execute(
            """
            SELECT d.id, d.user_id, d.qualification, d.registration_number,
                   d.approval_status, d.reviewed_at, d.created_at,
                   u.full_name, u.email, u.contact_details, u.is_active,
                   ru.full_name AS reviewed_by_name,
                   (SELECT COUNT(*) FROM reports WHERE uploaded_by_user_id = u.id) AS uploaded_reports
            FROM doctors d
            JOIN users u ON u.id = d.user_id
            LEFT JOIN users ru ON ru.id = d.reviewed_by
            WHERE d.id = ?
            """,
            (doctor_id,),
        ).fetchone()
    finally:
        conn.close()

    if doc is None:
        abort(404, description="Doctor account not found.")
    return render_template("admin_doctor_detail.html", doctor=dict(doc))


@app.route("/admin/users/<int:user_id>/status", methods=["POST"])
@role_required("admin")
def admin_user_status(user_id):
    action = (request.form.get("action") or "").strip().upper()
    if action not in ("ACTIVATE", "DEACTIVATE"):
        abort(400, description="Invalid user status action.")

    if user_id == g.current_user["id"] and action == "DEACTIVATE":
        flash("You cannot deactivate your own admin account.", "error")
        return redirect(url_for("admin_dashboard")), 400

    new_active = 1 if action == "ACTIVATE" else 0
    conn = get_connection(get_db_path(app))
    try:
        target = conn.execute(
            "SELECT id, full_name, email, role FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if target is None:
            abort(404, description="User account not found.")

        conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (new_active, user_id))
        log_audit(
            conn,
            g.current_user["id"],
            "USER_ACTIVATED" if new_active else "USER_DEACTIVATED",
            "user",
            user_id,
            f"role={target['role']}, email={target['email']}",
        )
        conn.commit()
    finally:
        conn.close()

    state_word = "activated" if new_active else "deactivated"
    flash(f"User account ({target['full_name']}) has been {state_word}.", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/doctors/<int:doctor_id>/decision", methods=["POST"])
@role_required("admin")
def admin_doctor_decision(doctor_id):
    decision = (request.form.get("decision") or "").strip().upper()
    if decision not in ("APPROVED", "REJECTED"):
        abort(400, description="Invalid doctor approval decision.")

    conn = get_connection(get_db_path(app))
    try:
        doc = conn.execute(
            """
            SELECT d.id, d.registration_number, d.approval_status, u.email, u.full_name
            FROM doctors d
            JOIN users u ON u.id = d.user_id
            WHERE d.id = ?
            """,
            (doctor_id,),
        ).fetchone()
        if doc is None:
            abort(404, description="Doctor account not found.")

        conn.execute(
            """
            UPDATE doctors
            SET approval_status = ?, reviewed_by = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (decision, g.current_user["id"], utc_now_iso(), doctor_id),
        )
        log_audit(
            conn,
            g.current_user["id"],
            f"DOCTOR_{decision}",
            "doctor",
            doctor_id,
            f"reg={doc['registration_number']}, email={doc['email']}",
        )
        conn.commit()
    finally:
        conn.close()

    flash(f"Doctor account ({doc['full_name']}) marked as {decision}.", "success")
    return redirect(url_for("admin_dashboard"))


# -------------------- AI Chatbot Routes --------------------
def _chat_access_required(view):
    from functools import wraps

    @wraps(view)
    def wrapped(*args, **kwargs):
        user = g.current_user
        if user is None:
            return redirect(url_for("login", next=request.path))
        if user["role"] == "patient":
            return view(*args, **kwargs)
        if user["role"] == "doctor" and user["approval_status"] == "APPROVED":
            return view(*args, **kwargs)
        abort(403, description="Only patients and approved doctors can access the AI chatbot.")

    return wrapped


def _list_authorized_reports_for_chat(user):
    conn = get_connection(get_db_path(app))
    try:
        if user["role"] == "patient":
            rows = conn.execute(
                """
                SELECT r.id, r.report_code, r.predicted_class, r.top_confidence, r.created_at
                FROM reports r
                WHERE r.patient_record_id = ?
                ORDER BY r.id DESC
                """,
                (user["patient_record_id"],),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.id, r.report_code, r.predicted_class, r.top_confidence, r.created_at,
                       p.patient_id AS patient_code
                FROM reports r
                LEFT JOIN patients p ON p.id = r.patient_record_id
                WHERE r.patient_record_id IS NOT NULL OR r.uploaded_by_user_id = ?
                ORDER BY r.id DESC
                """,
                (user["id"],),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _get_authorized_chat_report(user, report_id):
    if not report_id:
        return None
    conn = get_connection(get_db_path(app))
    try:
        row = conn.execute(
            """
            SELECT id, report_code, patient_record_id, uploaded_by_user_id,
                   predicted_class, covid_prob, normal_prob, pneumonia_prob,
                   top_confidence, gradcam_image_path, created_at
            FROM reports
            WHERE id = ?
            """,
            (report_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        abort(404, description="Referenced report not found.")
    if user["role"] == "patient" and row["patient_record_id"] != user["patient_record_id"]:
        abort(403, description="You cannot access another patient's report through the chatbot.")
    if user["role"] == "doctor" and row["patient_record_id"] is None and row["uploaded_by_user_id"] != user["id"]:
        abort(403, description="You do not have permission to reference this report.")
    return dict(row)


def _get_owned_chat_session(conn, user, session_id):
    row = conn.execute(
        "SELECT * FROM chat_sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        abort(404, description="Chat session not found.")
    if row["user_id"] != user["id"]:
        abort(403, description="You can only access your own chat history.")
    return dict(row)


def _get_patient_pending_report_metrics(user):
    """Return non-identifying metrics dict from the patient's unsaved session prediction."""
    if user["role"] != "patient":
        return None
    pending = session.get("pending_report")
    if not isinstance(pending, dict) or pending.get("owner_user_id") != user["id"]:
        return None
    probs = pending.get("probs") or []
    if len(probs) != 3:
        return None
    return {
        "id": None,
        "report_code": "Unsaved latest prediction",
        "predicted_class": pending["predicted_class"],
        "covid_prob": float(probs[0]),
        "normal_prob": float(probs[1]),
        "pneumonia_prob": float(probs[2]),
        "top_confidence": float(pending["top_probability"]),
        "has_gradcam": bool(pending.get("has_gradcam")),
        "created_at": pending.get("timestamp", ""),
    }


@app.route("/chat", methods=["GET"])
@_chat_access_required
def chat_page():
    user = g.current_user
    _, config_reason = read_chatbot_config()
    chat_configured = config_reason is None

    available_reports = _list_authorized_reports_for_chat(user)
    requested_session_id = request.args.get("session_id", type=int)
    requested_report_id = request.args.get("report_id", type=int)

    selected_report = None
    context_label = ""
    if requested_report_id:
        selected_report = _get_authorized_chat_report(user, requested_report_id)
        context_label = f"Selected report ({selected_report.get('report_code') or ('#' + str(selected_report['id']))})"

    conn = get_connection(get_db_path(app))
    try:
        sessions_list = [
            dict(r)
            for r in conn.execute(
                """
                SELECT s.id, s.title, s.report_id, s.updated_at,
                       r.report_code, r.predicted_class
                FROM chat_sessions s
                LEFT JOIN reports r ON r.id = s.report_id
                WHERE s.user_id = ?
                ORDER BY s.updated_at DESC, s.id DESC
                """,
                (user["id"],),
            ).fetchall()
        ]

        active_session = None
        messages = []
        if requested_session_id:
            active_session = _get_owned_chat_session(conn, user, requested_session_id)
            messages = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, sender_role, content, created_at
                    FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (active_session["id"],),
                ).fetchall()
            ]
            if active_session.get("report_id") and selected_report is None:
                rrow = conn.execute(
                    """
                    SELECT id, report_code, patient_record_id, uploaded_by_user_id,
                           predicted_class, covid_prob, normal_prob, pneumonia_prob,
                           top_confidence, gradcam_image_path, created_at
                    FROM reports WHERE id = ?
                    """,
                    (active_session["report_id"],),
                ).fetchone()
                if rrow:
                    if user["role"] == "doctor" or rrow["patient_record_id"] == user["patient_record_id"]:
                        selected_report = dict(rrow)
                        context_label = f"Conversation report ({selected_report.get('report_code') or ('#' + str(selected_report['id']))})"
    finally:
        conn.close()

    # For patients starting a new chat with no explicit report selected, display what default context will be used
    pending_metrics = _get_patient_pending_report_metrics(user)
    if selected_report is None and active_session is None and user["role"] == "patient":
        if pending_metrics is not None and (
            not available_reports or pending_metrics["created_at"] >= available_reports[0]["created_at"]
        ):
            context_label = f"Latest unsaved prediction ({pending_metrics['predicted_class']}, {pending_metrics['top_confidence']*100:.2f}%)"
        elif available_reports:
            latest = available_reports[0]
            context_label = (
                f"Latest saved report ({latest.get('report_code') or ('#' + str(latest['id']))} — "
                f"{latest['predicted_class']}, {latest['top_confidence']*100:.2f}%)"
            )

    return render_template(
        "chat.html",
        sessions=sessions_list,
        active_session=active_session,
        messages=messages,
        available_reports=available_reports,
        selected_report=selected_report,
        context_label=context_label,
        chat_configured=chat_configured,
        config_reason=config_reason,
        max_chars=MAX_USER_MESSAGE_CHARS,
    )


@app.route("/chat/send", methods=["POST"])
@_chat_access_required
def chat_send():
    user = g.current_user
    user_message = (request.form.get("message") or "").strip()
    if not user_message:
        flash("Please enter a question before sending.", "error")
        return redirect(url_for("chat_page"))
    if len(user_message) > MAX_USER_MESSAGE_CHARS:
        flash(f"Message is too long (maximum {MAX_USER_MESSAGE_CHARS} characters).", "error")
        return redirect(url_for("chat_page"))

    raw_session_id = (request.form.get("session_id") or "").strip()
    session_id = int(raw_session_id) if raw_session_id.isdigit() else None

    raw_report_id = (request.form.get("report_id") or "").strip()
    explicit_none = raw_report_id.lower() == "none"
    report_id = int(raw_report_id) if raw_report_id.isdigit() else None
    report_row = _get_authorized_chat_report(user, report_id) if report_id else None
    source_note = "selected_report" if report_row is not None else ""
    report_count = None

    now = utc_now_iso()
    conn = get_connection(get_db_path(app))
    try:
        if user["role"] == "patient":
            report_count = conn.execute(
                "SELECT COUNT(*) FROM reports WHERE patient_record_id = ?",
                (user["patient_record_id"],),
            ).fetchone()[0]

        if session_id is not None:
            active_session = _get_owned_chat_session(conn, user, session_id)
            if report_row is not None and active_session.get("report_id") != report_row["id"]:
                conn.execute(
                    "UPDATE chat_sessions SET report_id = ?, patient_record_id = ?, updated_at = ? WHERE id = ?",
                    (report_row["id"], report_row["patient_record_id"], now, session_id),
                )
                active_session["report_id"] = report_row["id"]
            elif explicit_none:
                report_row = None
                source_note = ""
            elif report_row is None and active_session.get("report_id"):
                report_row = _get_authorized_chat_report(user, active_session["report_id"])
                source_note = "selected_report"
            elif report_row is None and user["role"] == "patient":
                # Fallback to patient's latest unsaved prediction or latest saved report
                pending_metrics = _get_patient_pending_report_metrics(user)
                latest_row = conn.execute(
                    """
                    SELECT id, report_code, patient_record_id, uploaded_by_user_id,
                           predicted_class, covid_prob, normal_prob, pneumonia_prob,
                           top_confidence, gradcam_image_path, created_at
                    FROM reports
                    WHERE patient_record_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (user["patient_record_id"],),
                ).fetchone()
                if pending_metrics is not None and (
                    latest_row is None or pending_metrics["created_at"] >= latest_row["created_at"]
                ):
                    report_row = pending_metrics
                    source_note = "latest_unsaved_prediction"
                elif latest_row is not None:
                    report_row = dict(latest_row)
                    source_note = "latest_saved_report"
                    conn.execute(
                        "UPDATE chat_sessions SET report_id = ?, patient_record_id = ?, updated_at = ? WHERE id = ?",
                        (report_row["id"], report_row["patient_record_id"], now, session_id),
                    )
        else:
            # New conversation: for patients (unless explicitly choosing 'none'),
            # default to latest unsaved prediction or latest saved report.
            # For doctors: NEVER auto-select a patient's report to avoid mixing patients.
            if report_row is None and not explicit_none and user["role"] == "patient":
                pending_metrics = _get_patient_pending_report_metrics(user)
                latest_row = conn.execute(
                    """
                    SELECT id, report_code, patient_record_id, uploaded_by_user_id,
                           predicted_class, covid_prob, normal_prob, pneumonia_prob,
                           top_confidence, gradcam_image_path, created_at
                    FROM reports
                    WHERE patient_record_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (user["patient_record_id"],),
                ).fetchone()
                if pending_metrics is not None and (
                    latest_row is None or pending_metrics["created_at"] >= latest_row["created_at"]
                ):
                    report_row = pending_metrics
                    source_note = "latest_unsaved_prediction"
                elif latest_row is not None:
                    report_row = dict(latest_row)
                    source_note = "latest_saved_report"

            title = user_message[:48] + ("..." if len(user_message) > 48 else "")
            linked_patient_id = (
                report_row.get("patient_record_id")
                if report_row is not None and report_row.get("id") is not None
                else (user["patient_record_id"] if user["role"] == "patient" else None)
            )
            cur = conn.execute(
                """
                INSERT INTO chat_sessions (user_id, patient_record_id, report_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user["id"],
                    linked_patient_id,
                    report_row["id"] if (report_row and report_row.get("id") is not None) else None,
                    title,
                    now,
                    now,
                ),
            )
            session_id = cur.lastrowid

        conn.execute(
            """
            INSERT INTO chat_messages (session_id, sender_role, content, created_at)
            VALUES (?, 'user', ?, ?)
            """,
            (session_id, user_message, now),
        )
        history = [
            dict(r)
            for r in conn.execute(
                """
                SELECT sender_role, content
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        ]
        conn.commit()
    finally:
        conn.close()

    # Call external LLM outside DB write lock (never sends PII/Patient ID/images)
    reply = generate_chat_reply(
        history,
        report_row=report_row,
        source_note=source_note,
        report_count=report_count,
    )
    sender_role = "assistant" if reply["status"] == "OK" else "system"

    conn = get_connection(get_db_path(app))
    try:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, sender_role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, sender_role, reply["content"], utc_now_iso()),
        )
        conn.execute(
            "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
            (utc_now_iso(), session_id),
        )
        conn.commit()
    finally:
        conn.close()

    return redirect(url_for("chat_page", session_id=session_id))


@app.route("/chat/<int:session_id>/delete", methods=["POST"])
@_chat_access_required
def chat_delete(session_id):
    conn = get_connection(get_db_path(app))
    try:
        _get_owned_chat_session(conn, g.current_user, session_id)
        conn.execute("DELETE FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, g.current_user["id"]))
        conn.commit()
    finally:
        conn.close()
    flash("Conversation deleted.", "info")
    return redirect(url_for("chat_page"))


# -------------------- Contact Us & Patient Support Query System --------------------
SUPPORT_STATUSES = ("NEW", "IN_PROGRESS", "RESOLVED")


def _generate_support_query_id():
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"QRY-{stamp}-{secrets.token_hex(4).upper()}"


def _create_support_query_and_notify(
    conn, sender_type, sender_name, sender_email, subject, message, user_id=None, patient_code=None
):
    """Save a support query first, send admin email notification, then record exact outcome."""
    query_id = _generate_support_query_id()
    now = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO support_queries (
            query_id, user_id, patient_code, sender_type,
            sender_name, sender_email, subject, message,
            status, created_at, email_notification_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'NEW', ?, 'PENDING')
        """,
        (query_id, user_id, patient_code, sender_type, sender_name, sender_email, subject, message, now),
    )
    row_id = cur.lastrowid
    log_audit(
        conn,
        user_id,
        "SUPPORT_QUERY_SUBMITTED",
        "support_query",
        row_id,
        f"query_id={query_id};source={sender_type}",
    )
    conn.commit()

    notify_res = send_support_query_notification(
        {
            "query_id": query_id,
            "sender_type": sender_type,
            "sender_name": sender_name,
            "sender_email": sender_email,
            "patient_code": patient_code,
            "subject": subject,
            "message": message,
            "created_at": now,
        }
    )
    email_status = notify_res.get("status") or ("SENT" if notify_res.get("ok") else "FAILED")
    conn.execute(
        "UPDATE support_queries SET email_notification_status = ? WHERE id = ?",
        (email_status, row_id),
    )
    conn.commit()
    return row_id, query_id, email_status


@app.route("/contact", methods=["GET", "POST"])
def contact_us():
    # Logged-in patients get routed to their dedicated auto-filled form
    if request.method == "GET" and g.current_user and g.current_user["role"] == "patient":
        return redirect(url_for("patient_support"))

    form_data = {"full_name": "", "email": "", "subject": "", "message": ""}
    error = None
    submitted_qid = None
    email_status = None

    if request.method == "POST":
        # Honeypot spam trap: bots filling the hidden 'website' field are silently ignored
        if (request.form.get("website") or "").strip():
            flash("Thank you. Your message has been received.", "success")
            return redirect(url_for("contact_us"))

        form_data = {
            "full_name": (request.form.get("full_name") or "").strip(),
            "email": (request.form.get("email") or "").strip().lower(),
            "subject": (request.form.get("subject") or "").strip(),
            "message": (request.form.get("message") or "").strip(),
        }

        if len(form_data["full_name"]) < 2 or len(form_data["full_name"]) > 120:
            error = "Full name must be between 2 and 120 characters."
        elif not validate_email(form_data["email"]):
            error = "Please enter a valid email address."
        elif len(form_data["subject"]) < 3 or len(form_data["subject"]) > 150:
            error = "Subject must be between 3 and 150 characters."
        elif len(form_data["message"]) < 10 or len(form_data["message"]) > 3000:
            error = "Message must be between 10 and 3000 characters."
        else:
            conn = get_connection(get_db_path(app))
            try:
                ip_bucket = f"support_ip:{_client_ip()}"
                if not check_and_record_rate_limit(conn, ip_bucket, max_events=5, window_seconds=900):
                    error = "Too many enquiries submitted recently. Please wait 15 minutes and try again."
                else:
                    _row_id, submitted_qid, email_status = _create_support_query_and_notify(
                        conn,
                        sender_type="public",
                        sender_name=form_data["full_name"],
                        sender_email=form_data["email"],
                        subject=form_data["subject"],
                        message=form_data["message"],
                        user_id=None,
                        patient_code=None,
                    )
                    form_data = {"full_name": "", "email": "", "subject": "", "message": ""}
            finally:
                conn.close()

    status_code = 429 if (error and "Too many" in error) else (400 if error else 200)
    return (
        render_template(
            "contact.html",
            form_data=form_data,
            error=error,
            submitted_qid=submitted_qid,
            email_status=email_status,
        ),
        status_code,
    )


@app.route("/patient/support", methods=["GET", "POST"])
@role_required("patient")
def patient_support():
    user = g.current_user
    form_data = {"subject": "", "message": ""}
    error = None
    submitted_qid = None
    email_status = None

    if request.method == "POST":
        form_data = {
            "subject": (request.form.get("subject") or "").strip(),
            "message": (request.form.get("message") or "").strip(),
        }
        if len(form_data["subject"]) < 3 or len(form_data["subject"]) > 150:
            error = "Subject must be between 3 and 150 characters."
        elif len(form_data["message"]) < 10 or len(form_data["message"]) > 3000:
            error = "Message must be between 10 and 3000 characters."
        else:
            conn = get_connection(get_db_path(app))
            try:
                _row_id, submitted_qid, email_status = _create_support_query_and_notify(
                    conn,
                    sender_type="patient",
                    sender_name=user["full_name"],
                    sender_email=user["email"],
                    subject=form_data["subject"],
                    message=form_data["message"],
                    user_id=user["id"],
                    patient_code=user.get("patient_code"),
                )
                form_data = {"subject": "", "message": ""}
            finally:
                conn.close()

    return (
        render_template(
            "patient_support.html",
            form_data=form_data,
            error=error,
            submitted_qid=submitted_qid,
            email_status=email_status,
        ),
        400 if error else 200,
    )


@app.route("/patient/support/requests")
@role_required("patient")
def patient_support_requests():
    conn = get_connection(get_db_path(app))
    try:
        rows = conn.execute(
            """
            SELECT id, query_id, subject, message, admin_reply, status,
                   created_at, replied_at, email_notification_status
            FROM support_queries
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (g.current_user["id"],),
        ).fetchall()
    finally:
        conn.close()
    return render_template("patient_support_requests.html", queries=[dict(r) for r in rows])


@app.route("/admin/queries")
@role_required("admin")
def admin_queries():
    status_filter = (request.args.get("status") or "").strip().upper()
    source_filter = (request.args.get("source") or "").strip().lower()
    search_q = (request.args.get("q") or "").strip()

    clauses = []
    params = []
    if status_filter in SUPPORT_STATUSES:
        clauses.append("sq.status = ?")
        params.append(status_filter)
    else:
        status_filter = ""
    if source_filter in ("public", "patient"):
        clauses.append("sq.sender_type = ?")
        params.append(source_filter)
    else:
        source_filter = ""
    if search_q:
        like = f"%{search_q}%"
        clauses.append(
            "(sq.query_id LIKE ? COLLATE NOCASE OR sq.sender_name LIKE ? COLLATE NOCASE "
            "OR sq.sender_email LIKE ? COLLATE NOCASE OR sq.subject LIKE ? COLLATE NOCASE "
            "OR COALESCE(sq.patient_code, '') LIKE ? COLLATE NOCASE)"
        )
        params.extend([like, like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = get_connection(get_db_path(app))
    try:
        q_counts = {
            "total": conn.execute("SELECT COUNT(*) FROM support_queries").fetchone()[0],
            "new": conn.execute("SELECT COUNT(*) FROM support_queries WHERE status = 'NEW'").fetchone()[0],
            "in_progress": conn.execute("SELECT COUNT(*) FROM support_queries WHERE status = 'IN_PROGRESS'").fetchone()[0],
            "resolved": conn.execute("SELECT COUNT(*) FROM support_queries WHERE status = 'RESOLVED'").fetchone()[0],
            "public": conn.execute("SELECT COUNT(*) FROM support_queries WHERE sender_type = 'public'").fetchone()[0],
            "patient": conn.execute("SELECT COUNT(*) FROM support_queries WHERE sender_type = 'patient'").fetchone()[0],
        }
        rows = conn.execute(
            f"""
            SELECT sq.*, u.full_name AS replied_by_name
            FROM support_queries sq
            LEFT JOIN users u ON u.id = sq.replied_by
            {where_sql}
            ORDER BY CASE sq.status WHEN 'NEW' THEN 0 WHEN 'IN_PROGRESS' THEN 1 ELSE 2 END, sq.id DESC
            """,
            params,
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "admin_queries.html",
        queries=[dict(r) for r in rows],
        q_counts=q_counts,
        status_filter=status_filter,
        source_filter=source_filter,
        search_q=search_q,
    )


@app.route("/admin/queries/<int:qid>")
@role_required("admin")
def admin_query_detail(qid):
    conn = get_connection(get_db_path(app))
    try:
        row = conn.execute(
            """
            SELECT sq.*, u.full_name AS replied_by_name, u.email AS replied_by_email
            FROM support_queries sq
            LEFT JOIN users u ON u.id = sq.replied_by
            WHERE sq.id = ?
            """,
            (qid,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        abort(404, description="Support query not found.")
    return render_template("admin_query_detail.html", query=dict(row))


@app.route("/admin/queries/<int:qid>/status", methods=["POST"])
@role_required("admin")
def admin_query_status(qid):
    new_status = (request.form.get("status") or "").strip().upper()
    if new_status not in SUPPORT_STATUSES:
        abort(400, description="Invalid support query status.")

    conn = get_connection(get_db_path(app))
    try:
        row = conn.execute("SELECT id, query_id FROM support_queries WHERE id = ?", (qid,)).fetchone()
        if row is None:
            abort(404, description="Support query not found.")
        conn.execute("UPDATE support_queries SET status = ? WHERE id = ?", (new_status, qid))
        log_audit(
            conn,
            g.current_user["id"],
            "SUPPORT_QUERY_STATUS",
            "support_query",
            qid,
            f"query_id={row['query_id']};status={new_status}",
        )
        conn.commit()
    finally:
        conn.close()
    flash(f"Query status updated to {new_status.replace('_', ' ').title()}.", "success")
    return redirect(url_for("admin_query_detail", qid=qid))


@app.route("/admin/queries/<int:qid>/reply", methods=["POST"])
@role_required("admin")
def admin_query_reply(qid):
    reply_text = (request.form.get("reply_message") or "").strip()
    new_status = (request.form.get("status") or "RESOLVED").strip().upper()
    if new_status not in SUPPORT_STATUSES:
        new_status = "RESOLVED"
    if len(reply_text) < 2 or len(reply_text) > 3000:
        flash("Reply message must be between 2 and 3000 characters.", "error")
        return redirect(url_for("admin_query_detail", qid=qid))

    replied_at = utc_now_iso()
    conn = get_connection(get_db_path(app))
    try:
        row = conn.execute("SELECT * FROM support_queries WHERE id = ?", (qid,)).fetchone()
        if row is None:
            abort(404, description="Support query not found.")
        query_data = dict(row)

        conn.execute(
            """
            UPDATE support_queries
            SET admin_reply = ?, replied_by = ?, replied_at = ?, status = ?
            WHERE id = ?
            """,
            (reply_text, g.current_user["id"], replied_at, new_status, qid),
        )
        conn.commit()

        mail_res = send_support_reply_email(query_data, reply_text, replied_at)
        reply_email_status = mail_res.get("status") or ("SENT" if mail_res.get("ok") else "FAILED")
        conn.execute(
            "UPDATE support_queries SET reply_email_status = ? WHERE id = ?",
            (reply_email_status, qid),
        )
        log_audit(
            conn,
            g.current_user["id"],
            "SUPPORT_QUERY_REPLIED",
            "support_query",
            qid,
            f"query_id={query_data['query_id']};email={reply_email_status};status={new_status}",
        )
        conn.commit()
    finally:
        conn.close()

    if reply_email_status == "SENT":
        flash("Reply saved and emailed to the sender successfully.", "success")
    elif reply_email_status == "UNCONFIGURED":
        flash("Reply saved in the portal, but email delivery is unconfigured on the server.", "info")
    else:
        flash("Reply saved in the portal, but the email notification could not be delivered.", "error")
    return redirect(url_for("admin_query_detail", qid=qid))


# -------------------- Startup Initialization --------------------
init_db(get_db_path(app))
bootstrap_admin_from_env(get_db_path(app))
load_trained_model()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
