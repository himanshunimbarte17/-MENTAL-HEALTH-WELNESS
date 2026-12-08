"""Save which section each signed-in user uses to savedata.csv (opens in Excel).

Chat messages, check-in notes and photos are not written here.
"""
import csv
import os
import threading
from datetime import datetime

from flask import request, session

HEADER = ["Date", "Time", "Username", "Email", "Section", "Action", "Detail"]
SECTIONS = {"expression": "Expression AI", "checkin": "Mood Check-in",
            "meditation": "Meditation", "models": "Models & Privacy"}
lock = threading.Lock()


def init_savedata(app):
    app.config.setdefault("SAVEDATA_FILE", os.path.join(app.root_path, "savedata.csv"))

    def save(section, action, detail=""):
        now = datetime.now()
        row = [now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
               session.get("user", ""), session.get("email", ""), section, action, detail]
        # A leading quote stops Excel running typed text as a formula.
        row = [f"'{v}" if str(v).startswith(("=", "+", "-", "@")) else v for v in row]
        path = app.config["SAVEDATA_FILE"]
        try:
            with lock:
                new = not os.path.exists(path)
                with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as file:
                    writer = csv.writer(file)
                    if new:
                        writer.writerow(HEADER)
                    writer.writerow(row)
        except OSError:  # for example, the file is open in Excel
            app.logger.warning("Could not write to %s", path)

    @app.post("/api/activity")
    def activity():
        data = request.get_json(silent=True) or {}
        section = SECTIONS.get(data.get("section"))
        if section:
            video = str(data.get("video", ""))[:80]
            save(section, "Played video" if video else "Opened section", video)
        return "", 204

    @app.after_request
    def record(response):
        if not session.get("user"):
            return response
        endpoint = request.endpoint
        # "verify" redirects only when the code was correct.
        if endpoint == "verify" and response.status_code == 302:
            save("Login", "Signed in")
        elif response.status_code != 200:
            return response
        elif endpoint in ("predict", "predict_camera"):
            result = response.get_json(silent=True) or {}
            save(SECTIONS["expression"], "Uploaded photo" if endpoint == "predict" else "Used camera",
                 result.get("expression", ""))
        elif endpoint == "mood_checkin":
            result = response.get_json(silent=True) or {}
            save(SECTIONS["checkin"], "Got wellness plan",
                 f"mood: {result.get('mood')}, energy: {result.get('energy')}")
        elif endpoint == "chat":
            save("Chatbot", "Asked a question")
        return response
