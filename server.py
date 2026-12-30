"""Sert le site (dossier web/) et relie le front à l'agent.

En local : uvicorn server:app --reload
Render   : uvicorn server:app --host 0.0.0.0 --port $PORT
"""
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

import tools as twin_tools
from context import TWIN_SYSTEM_PROMPT

load_dotenv(override=True)

ROOT = Path(__file__).parent
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-5.4-mini")
MAX_ROUNDS = 5  # évite une boucle d'outils sans fin
PER_VISITOR = int(os.getenv("CHAT_PER_10_MIN", "20"))
PER_DAY = int(os.getenv("CHAT_PER_DAY", "500"))

client = OpenAI()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
hits: dict[str, deque] = defaultdict(deque)


def limit(key: str, maximum: int, seconds: int) -> None:
    """Limite en mémoire : suffisante pour une seule instance Render."""
    now, seen = time.time(), hits[key]
    while seen and seen[0] < now - seconds:
        seen.popleft()
    if len(seen) >= maximum:
        raise HTTPException(429, "Trop de demandes")
    seen.append(now)


def visitor(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=7000)
    history: list[Turn] = Field(default_factory=list, max_length=12)


class ContactIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: str = Field(max_length=120, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    message: str = Field(min_length=1, max_length=700)


def sse(**event) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def run_agent(messages: list):
    """La boucle d'app.py, en streaming, qui raconte chaque étape au front."""
    try:
        for _ in range(MAX_ROUNDS):
            calls: dict[int, dict] = {}
            text = ""
            stream = client.chat.completions.create(
                model=MODEL_NAME, messages=messages, tools=twin_tools.tools, stream=True
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    text += delta.content
                    yield sse(type="token", text=delta.content)
                for part in delta.tool_calls or []:
                    call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                    call["id"] = part.id or call["id"]
                    if part.function:
                        call["name"] += part.function.name or ""
                        call["arguments"] += part.function.arguments or ""
            if not calls:
                yield sse(type="done")
                return

            messages.append({
                "role": "assistant",
                "content": text or None,
                "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in calls.values()
                ],
            })
            for c in calls.values():
                try:
                    args = json.loads(c["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                yield sse(type="tool_start", id=c["id"], name=c["name"], args=args)
                function = SimpleNamespace(name=c["name"], arguments=c["arguments"] or "{}")
                try:
                    messages.extend(twin_tools.handle_tool_calls([SimpleNamespace(id=c["id"], function=function)]))
                    summary = "Terminé"
                except Exception as error:
                    print(f"Tool failed: {c['name']}: {type(error).__name__}", flush=True)
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": "The tool failed. Nothing was recorded."})
                    summary = "Échec"
                yield sse(type="tool_end", id=c["id"], summary=summary)
        yield sse(type="error", message="Je n'ai pas réussi à terminer cette réponse. Réessayez.")
    except Exception as error:
        print(f"Chat failed: {type(error).__name__}: {error}", flush=True)
        yield sse(type="error", message="Mon double est indisponible pour le moment. Réessayez, ou écrivez-moi.")


@app.post("/api/chat")
def chat(body: ChatIn, request: Request):
    limit("chat:" + visitor(request), PER_VISITOR, 600)
    limit("chat:all", PER_DAY, 86400)
    messages = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]
    messages += [turn.model_dump() for turn in body.history]
    messages.append({"role": "user", "content": body.message})
    return StreamingResponse(run_agent(messages), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/contact")
def contact(body: ContactIn, request: Request):
    limit("contact:" + visitor(request), 5, 3600)
    limit("contact:all", 50, 86400)
    if not (twin_tools.pushover_user and twin_tools.pushover_token):
        raise HTTPException(503, "Notifications non configurées")
    try:
        twin_tools.record_user_details(body.email, body.name, body.message)
    except Exception as error:
        print(f"Contact failed: {type(error).__name__}", flush=True)
        raise HTTPException(502, "Envoi impossible")
    return {"ok": True}


@app.get("/api/cv.pdf")
def cv():
    return FileResponse(ROOT / "linkedin.pdf", media_type="application/pdf", filename="CV Amina EL KHATTABI.pdf")


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/profile.json")
def profile():
    return FileResponse(ROOT / "web" / "profile.json")


@app.get("/photo.png")
def photo():
    """Portrait facultatif : sans web/photo.png, le front garde son illustration."""
    path = ROOT / "web" / "photo.png"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)
