"""A mock llama.cpp router (OpenAI-compatible) for tests.

Dispatches on ``response_format.json_schema.name`` and returns schema-valid JSON. Planner/critique
responses read the JSON blocks that sakuga embeds in its prompts (<grid>, <candidates>, <events>).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCENES = ["temple_shrine", "street", "food", "nightlife", "nature", "garden", "transport", "skyline"]
TIMES = ["dawn", "morning", "midday", "golden_hour", "night"]


def _text(messages: list[dict]) -> str:
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out += [p.get("text", "") for p in c if p.get("type") == "text"]
    return "\n".join(out)


def _images(messages: list[dict]) -> list[str]:
    urls = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            urls += [p["image_url"]["url"] for p in c if p.get("type") == "image_url"]
    return urls


def _block(text: str, name: str):
    m = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return json.loads(m.group(1)) if m else None


class MockLLM:
    def __init__(self, models=("Qwen3.5-9B-UD-Q4_K_XL", "Qwen3.6-35B-A3B-Q4_K_M")):
        self.models = {m: "unloaded" for m in models}
        self.calls: list[dict] = []
        self.unloads: list[str] = []
        self.fail_first_plan = False
        self.plan_attempts = 0
        self.critique_calls = 0
        self._srv: ThreadingHTTPServer | None = None
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ handlers
    def respond(self, body: dict) -> dict:
        model = body.get("model")
        with self.lock:
            self.calls.append(body)
            if model in self.models:
                for k in self.models:
                    self.models[k] = "unloaded"
                self.models[model] = "loaded"
        rf = body.get("response_format") or {}
        name = (rf.get("json_schema") or {}).get("name")
        text = _text(body["messages"])
        imgs = _images(body["messages"])
        fn = getattr(self, f"h_{name}", None)
        obj = fn(text, imgs, body) if fn else {"ok": True}
        content = obj if isinstance(obj, str) else json.dumps(obj)
        return {"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": "mock"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    def h_SmokeTest(self, text, imgs, body):
        return {"shape": "circle", "color": "red"}

    def h_MediaTags(self, text, imgs, body):
        h = int(hashlib.sha1((imgs[0] if imgs else text).encode()).hexdigest(), 16)
        m = re.search(r"spans ([\d.]+)s-([\d.]+)s", text)
        best = (float(m.group(1)) + float(m.group(2))) / 2 if m else 0.0
        ov = 5 + h % 5
        return {
            "caption": f"A scene number {h % 97} in Japan", "subjects": ["torii gates", "lanterns"][: 1 + h % 2],
            "scene_type": SCENES[h % len(SCENES)], "place_guess": "Kyoto street", "time_of_day": TIMES[h % len(TIMES)],
            "mood": ["serene", "neon"][: 1 + h % 2],
            "aesthetic": {"composition": ov, "light": ov, "subject": ov, "technical": ov, "overall": ov},
            "hook_potential": 4 + h % 6, "camera_motion": "walking" if m else "photo", "subject_x": 30 + h % 40,
            "defects": ["none"], "best_moment_s": best,
        }

    def h_DayNames(self, text, imgs, body):
        events = _block(text, "events") or []
        return {"day_title": "Kyoto / Fushimi Inari at dawn",
                "events": [{"id": e["id"], "title": f"Event {i + 1} {e.get('place') or ''}".strip()[:60]}
                           for i, e in enumerate(events)]}

    def h_ConceptList(self, text, imgs, body):
        n = int(re.search(r"Propose (\d+)", text).group(1)) if re.search(r"Propose (\d+)", text) else 2
        return {"concepts": [{
            "title": f"Concept {i + 1}", "theme": "Neon nights and quiet temples", "keywords": ["temple", "neon"],
            "scene_types": ["temple_shrine", "nightlife"], "mood": ["dreamy"], "energy": "high",
            "hook_text": "Japan hits different", "music_vibe": "upbeat city pop",
            "song_ideas": ["Plastic Love - Mariya Takeuchi"]} for i in range(n)]}

    def h_EDLPlan(self, text, imgs, body):
        with self.lock:
            self.plan_attempts += 1
            attempt = self.plan_attempts
        grid = _block(text, "grid")
        cands = _block(text, "candidates")
        if grid is None or cands is None:  # repair turn: reuse the first message's blocks
            first = _text(body["messages"][:2])
            grid, cands = _block(first, "grid"), _block(first, "candidates")
        if self.fail_first_plan and attempt == 1:
            return {"title": "bad", "hook_text": "x", "hero_slot": 0, "rationale": "",
                    "slots": [{"slot": 0, "clip": "c999", "in_s": 0, "speed": 1, "motion": "none",
                               "transition_in": "cut", "label": ""}]}
        slots = []
        pool = list(cands)
        for s in grid["slots"]:
            c = pool.pop(0)
            if c["kind"] == "video":
                speed = 1.0
                in_s = c["window"][0]
            else:
                speed, in_s = 1.0, 0.0
            slots.append({"slot": s["i"], "clip": c["id"], "in_s": in_s, "speed": speed,
                          "motion": "zoom_in" if c["kind"] == "photo" else "none",
                          "transition_in": "cut", "label": ""})
        return {"title": "Mock reel", "hook_text": "Japan in 20 seconds", "hero_slot": grid["drop_slot"],
                "slots": slots, "rationale": "mock"}

    def h_Critique(self, text, imgs, body):
        with self.lock:
            self.critique_calls += 1
            n = self.critique_calls
        sc = {"score": 7, "notes": "ok"}
        return {"hook": sc, "pacing": sc, "repetition": sc, "color_consistency": sc, "bad_frames": sc,
                "text_legibility": sc, "overall": 6 if n == 1 else 8,
                "issues": [{"slot": 1, "problem": "weak shot", "severity": "medium"}] if n == 1 else [],
                "swaps": [{"slot": 1, "replace_with": "", "reason": "stronger alternative"}] if n == 1 else [],
                "verdict": "revise" if n == 1 else "ship"}

    def h_InstagramCaption(self, text, imgs, body):
        return {"caption": "Dawn at Fushimi Inari, neon at night.\nWhich city is your favourite?",
                "hashtags": ["#japan", "#japantravel", "#kyoto", "#tokyo", "#fushimiinari", "#travelreels"],
                "location_tag": "Fushimi Inari Taisha", "alt_text": "A fast-cut reel of Kyoto shrines and Tokyo streets."}

    # ------------------------------------------------------------------ server
    def start(self) -> str:
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/health"):
                    return self._send(200, {"status": "ok"})
                if self.path.startswith("/models") or self.path.startswith("/v1/models"):
                    return self._send(200, {"data": [
                        {"id": k, "status": {"value": v}, "architecture": {"input_modalities": ["text", "image"]}}
                        for k, v in mock.models.items()]})
                return self._send(404, {"error": "nope"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/models/unload":
                    mock.unloads.append(body.get("model"))
                    mock.models[body.get("model")] = "unloaded"
                    return self._send(200, {"success": True})
                if self.path == "/models/load":
                    mock.models[body.get("model")] = "loaded"
                    return self._send(200, {"success": True})
                if self.path == "/v1/chat/completions":
                    if self.headers.get("Authorization") != "Bearer local-ai":
                        return self._send(401, {"error": "bad key"})
                    return self._send(200, mock.respond(body))
                return self._send(404, {"error": "nope"})

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._srv.server_address[1]}/v1"

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
