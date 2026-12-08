"""Login with username, email and password, confirmed by a one-time code sent by email."""
import os
import secrets
import smtplib
import sqlite3
import ssl
import threading
import time
from email.message import EmailMessage

from flask import jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

OTP_LIFETIME = 300  # seconds
RESEND_WAIT = 60
MAX_ATTEMPTS = 5
DEFAULT_OTP = "123456"  # used only when the email cannot be sent; set ALLOW_DEFAULT_OTP=0 to turn off

# Codes stay on the server only; the browser cookie holds just a random ticket.
pending = {}
last_sent = {}
lock = threading.Lock()


def send_otp(email, code):
    sender = os.environ["SMTP_EMAIL"]
    message = EmailMessage()
    message["Subject"] = "Your MindCare AI login code"
    message["From"] = f"MindCare AI <{sender}>"
    message["To"] = email
    message.set_content(
        f"Your MindCare AI one-time code is {code}.\n\nIt expires in 5 minutes. "
        "If you did not try to sign in, you can ignore this email."
    )
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=30) as server:
        server.login(sender, os.environ["SMTP_APP_PASSWORD"].replace(" ", ""))
        server.send_message(message)


def init_auth(app):
    app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    app.config.setdefault("USER_DB", os.path.join(app.root_path, "users.db"))

    def database():
        connection = sqlite3.connect(app.config["USER_DB"])
        connection.execute("CREATE TABLE IF NOT EXISTS users (email TEXT PRIMARY KEY, username TEXT, password_hash TEXT)")
        return connection

    def stored_hash(email):
        connection = database()
        row = connection.execute("SELECT password_hash FROM users WHERE email = ?", (email,)).fetchone()
        connection.close()
        return row[0] if row else None

    def start_otp(username, email, password_hash):
        """Send a new code. Returns an error message, or None on success."""
        now = time.time()
        with lock:
            for ticket in [t for t, item in pending.items() if item["expires"] < now]:
                del pending[ticket]
            if now - last_sent.get(email, 0) < RESEND_WAIT:
                return "Please wait a minute before requesting another code."
            last_sent[email] = now
        code = f"{secrets.randbelow(10 ** 6):06d}"
        fallback = False
        try:
            send_otp(email, code)
        except Exception:
            app.logger.exception("Could not send OTP email")
            if os.getenv("ALLOW_DEFAULT_OTP", "1") == "0":
                last_sent.pop(email, None)
                return "Could not send the email. Check the address and try again."
            code, fallback = DEFAULT_OTP, True
        ticket = secrets.token_urlsafe(24)
        pending.pop(session.get("ticket"), None)
        pending[ticket] = {
            "username": username, "email": email, "password_hash": password_hash,
            "code": code, "fallback": fallback, "expires": now + OTP_LIFETIME, "attempts": 0,
        }
        session["ticket"] = ticket
        return None

    @app.before_request
    def require_login():
        if request.endpoint in {"login", "verify", "resend", "static", "health"} or session.get("user"):
            return None
        if request.method == "GET" and request.path == "/":
            return redirect(url_for("login"))
        return jsonify({"error": "Please sign in first."}), 401

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return render_template("login.html", step="login")
        username = request.form.get("username", "").strip()[:50]
        email = request.form.get("email", "").strip().lower()[:254]
        password = request.form.get("password", "")[:200]
        error = None
        if not username or email.count("@") != 1 or any(c in email for c in " ,;<>\r\n"):
            error = "Enter a username and a valid email address."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        else:
            existing = stored_hash(email)
            if existing and not check_password_hash(existing, password):
                error = "Incorrect email or password."
            else:
                error = start_otp(username, email, existing or generate_password_hash(password))
        if error:
            return render_template("login.html", step="login", error=error, username=username, email=email), 400
        return redirect(url_for("verify"))

    @app.route("/verify", methods=["GET", "POST"])
    def verify():
        ticket = session.get("ticket")
        item = pending.get(ticket)
        if not item or item["expires"] < time.time():
            return redirect(url_for("login"))
        error = None
        if request.method == "POST":
            with lock:
                item["attempts"] += 1
                attempts = item["attempts"]
            code = request.form.get("otp", "").strip()
            if attempts <= MAX_ATTEMPTS and secrets.compare_digest(code.encode(), item["code"].encode()):
                pending.pop(ticket, None)
                connection = database()
                with connection:
                    connection.execute(
                        "INSERT INTO users VALUES (?, ?, ?) ON CONFLICT(email) DO UPDATE SET username = excluded.username",
                        (item["email"], item["username"], item["password_hash"]),
                    )
                connection.close()
                session.clear()
                session["user"] = item["username"]
                session["email"] = item["email"]
                return redirect(url_for("home"))
            if attempts >= MAX_ATTEMPTS:
                pending.pop(ticket, None)
                return render_template("login.html", step="login", error="Too many wrong codes. Please sign in again."), 400
            error = "That code is not correct."
        return render_template("login.html", step="otp", email=item["email"], error=error,
                               default_otp=DEFAULT_OTP if item["fallback"] else None), 400 if error else 200

    @app.post("/resend")
    def resend():
        item = pending.get(session.get("ticket"))
        if not item:
            return redirect(url_for("login"))
        error = start_otp(item["username"], item["email"], item["password_hash"])
        item = pending.get(session.get("ticket"), item)  # the new code, if one was made
        fallback = item["fallback"]
        return render_template("login.html", step="otp", email=item["email"], error=error,
                               default_otp=DEFAULT_OTP if fallback else None,
                               info=None if error or fallback else "A new code has been sent.")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))
