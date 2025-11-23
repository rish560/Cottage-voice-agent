
import os
import uuid
import json
import shutil
import logging
from typing import Optional, Dict, Any
from datetime import datetime, timedelta

import httpx
import openai
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse, Response
from pydantic import BaseModel
from dotenv import load_dotenv
from dateutil import parser as date_parser

# load .env if present
load_dotenv()

# ---------- Config ----------
PORT = int(os.getenv("PORT", "3000"))
BOOKING_API_URL = os.getenv("BOOKING_API_URL", "").strip()  # if empty, orchestrator uses local stubs
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ELEVEN_KEY = os.getenv("ELEVEN_KEY")
ELEVEN_VOICE_ID = os.getenv("ELEVEN_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
ORCHESTRATOR_TOOL_KEY = os.getenv("ORCHESTRATOR_TOOL_KEY", "replace_me_secret")

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="Herry Orchestrator - Local (sample)")

# In-memory sessions
sessions: Dict[str, Dict[str, Any]] = {}

def ensure_session(session_id: Optional[str]) -> str:
    if session_id and session_id in sessions:
        return session_id
    sid = session_id or f"sess_{int(datetime.utcnow().timestamp() * 1000)}"
    if sid not in sessions:
        sessions[sid] = {"messages": [], "slots": {}, "bookingDraft": None}
    return sid

# ---------- Simple rule-based slot extractor (fallback) ----------
def rule_extract_slots(message: str, existing: Dict[str, Any]) -> Dict[str, Any]:
    import re
    s = existing.copy()
    text = message.lower()

    # guests
    m = re.search(r'\b(\d+)\b\s*(people|guests|persons|pax)?', text)
    if m:
        try:
            s["guests"] = int(m.group(1))
        except:
            pass

    # cottage preference keywords
    if "lake" in text or "lakeside" in text or "lakeview" in text:
        s["cottagePref"] = "lakeside"
    if "pine" in text or "forest" in text or "woodland" in text:
        s["cottagePref"] = "pine"
    if "sea" in text or "seaside" in text or "beach" in text or "bungalow" in text:
        s["cottagePref"] = "seaside"

    # iso dates
    iso_dates = re.findall(r'\d{4}-\d{2}-\d{2}', text)
    if iso_dates:
        s["startDate"] = iso_dates[0]
        if len(iso_dates) > 1:
            s["endDate"] = iso_dates[1]
        else:
            try:
                d = date_parser.isoparse(s["startDate"]).date()
                s["endDate"] = (d + timedelta(days=1)).isoformat()
            except:
                pass

    # simple next weekend
    if "next weekend" in text:
        today = datetime.utcnow().date()
        days_ahead = (5 - today.weekday() + 7) % 7
        if days_ahead == 0:
            days_ahead = 7
        sat = today + timedelta(days=days_ahead)
        sun = sat + timedelta(days=1)
        s["startDate"] = sat.isoformat()
        s["endDate"] = sun.isoformat()

    # email and name extraction
    email_m = re.search(r'([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})', message)
    if email_m:
        s["guestEmail"] = email_m.group(1)
    name_m = re.search(r'my name is ([A-Za-z ]{2,40})', message, re.IGNORECASE)
    if name_m:
        s["guestName"] = name_m.group(1).strip()

    return s

# ---------- OpenAI-based slot extractor ----------
async def extract_slots_with_openai(message: str, existing_slots: Dict[str, Any]) -> Dict[str, Any]:
    if not OPENAI_API_KEY:
        return rule_extract_slots(message, existing_slots)

    system = (
        "You are a booking assistant. Given user text, RETURN ONLY VALID JSON (no explanation) with fields: "
        "intent, startDate (YYYY-MM-DD|null), endDate (YYYY-MM-DD|null), guests (int|null), "
        "cottagePref ('lakeside'|'pine'|'seaside'|null), guestName (string|null), guestEmail (string|null), phone (string|null)."
    )
    user = f"User: {message}\nExisting slots: {json.dumps(existing_slots)}"
    try:
        # use ChatCompletion API (async)
        resp = await openai.ChatCompletion.acreate(
            model="gpt-4o-mini" if True else "gpt-4",
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            temperature=0
        )
        text = resp.choices[0].message.content
    except Exception as e:
        logging.warning(f"OpenAI call failed: {e}. Falling back to rule extractor.")
        return rule_extract_slots(message, existing_slots)

    # extract JSON substring
    import re
    m = re.search(r'\{[^\}]*\}', text, re.S)
    if not m:
        return rule_extract_slots(message, existing_slots)
    try:
        parsed = json.loads(m.group(0))
    except Exception:
        return rule_extract_slots(message, existing_slots)
    merged = existing_slots.copy()
    for k, v in parsed.items():
        if v is not None:
            merged[k] = v
    return merged

# ---------- Booking API wrappers (use mock stubs if BOOKING_API_URL not set) ----------
async def check_availability(cottageId: Optional[str], startDate: str, endDate: str, guests: Optional[int]) -> Dict[str, Any]:
    """
    If BOOKING_API_URL is set, call it. Otherwise return a mock available response.
    """
    if BOOKING_API_URL:
        url = f"{BOOKING_API_URL}/api/v1/availability"
        payload = {"cottageId": cottageId, "startDate": startDate, "endDate": endDate, "guests": guests}
        async with httpx.AsyncClient() as client:
            r = await client.post(url, json=payload, timeout=10.0)
            r.raise_for_status()
            return r.json()
    # Mock response (for testing)
    nights = max(1, (date_parser.isoparse(endDate).date() - date_parser.isoparse(startDate).date()).days)
    mock = {
        "available": True,
        "price": 5000 * nights,
        "nights": nights,
        "cottageDetails": {
            "id": cottageId or "c1",
            "name": "Lakeview Cottage (mock)",
            "pricePerNight": 5000,
            "images": ["file:///mnt/data/fd58a280-c3ad-4f4f-b74a-331011714937.png"]
        }
    }
    return mock

async def create_booking(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    If BOOKING_API_URL is set, call it. Otherwise create a mock booking object.
    """
    if BOOKING_API_URL:
        url = f"{BOOKING_API_URL}/api/v1/bookings"
        async with httpx.AsyncClient() as client:
            r = await client.post(url, json=payload, timeout=10.0)
            if r.status_code == 409:
                raise HTTPException(status_code=409, detail=r.json())
            r.raise_for_status()
            return r.json()
    # Mock booking creation
    booking = {
        "bookingId": f"mock_{uuid.uuid4().hex[:8]}",
        "status": "confirmed",
        "totalPrice": 5000,
        "cottageId": payload.get("cottageId", "c1"),
        "startDate": payload.get("startDate"),
        "endDate": payload.get("endDate"),
        "guestName": payload.get("guestName"),
        "guestEmail": payload.get("guestEmail"),
        "createdAt": datetime.utcnow().isoformat()
    }
    # Save to in-memory session if possible (not persistent)
    return booking

# ---------- STT (OpenAI Whisper) ----------
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

async def transcribe_with_whisper(upload_file: UploadFile) -> str:
    """
    Upload file (UploadFile) to OpenAI transcription endpoint. If OPENAI_API_KEY not set,
    returns a stub text explaining to use the text form for dev.
    """
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=501, detail="OPENAI_API_KEY not set. For dev, POST form field 'text' to /api/voice/stt.")
    tmp_name = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{upload_file.filename}")
    with open(tmp_name, "wb") as f:
        shutil.copyfileobj(upload_file.file, f)
    try:
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
        files = {"file": open(tmp_name, "rb")}
        data = {"model": "whisper-1"}
        async with httpx.AsyncClient() as client:
            resp = await client.post("https://api.openai.com/v1/audio/transcriptions", headers=headers, files=files, data=data, timeout=120.0)
        if resp.status_code >= 400:
            raise HTTPException(status_code=500, detail=f"Whisper error: {resp.text}")
        return resp.json().get("text", "")
    finally:
        try:
            os.remove(tmp_name)
        except:
            pass

# ---------- TTS (ElevenLabs) ----------
async def synthesize_elevenlabs(text: str) -> bytes:
    if not ELEVEN_KEY:
        raise HTTPException(status_code=501, detail="ELEVEN_KEY not configured. Set ELEVEN_KEY to enable TTS.")
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"
    headers = {"xi-api-key": ELEVEN_KEY, "Content-Type": "application/json"}
    payload = {"text": text}
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(url, json=payload, headers=headers)
        if r.status_code >= 400:
            raise HTTPException(status_code=500, detail=f"ElevenLabs TTS error: {r.text}")
        return r.content

# ---------- Models ----------
class AgentQuery(BaseModel):
    sessionId: Optional[str] = None
    message: str

# ---------- Basic routes (health + test) ----------
@app.get("/")
def root():
    return {"message": "Herry Orchestrator (local) running"}

@app.get("/api/test")
def test():
    return {"status": "ok", "msg": "Test API working"}

# Serve the uploaded image at a stable URL so frontend / tools can reference it.
# Developer instruction: use the uploaded local path as the url. We expose it here.
LOCAL_UPLOADED_IMAGE_PATH = "/mnt/data/fd58a280-c3ad-4f4f-b74a-331011714937.png"

@app.get("/static/cottage-image")
def static_cottage_image():
    if not os.path.exists(LOCAL_UPLOADED_IMAGE_PATH):
        raise HTTPException(status_code=404, detail="image not found on disk")
    return FileResponse(LOCAL_UPLOADED_IMAGE_PATH, media_type="image/png")

# ---------- Voice endpoints ----------
@app.post("/api/voice/stt")
async def api_voice_stt(file: UploadFile = File(None), text: Optional[str] = Form(None)):
    """
    If 'text' provided (dev shortcut), return it. Otherwise expect file upload and run Whisper transcription.
    """
    if text:
        return {"text": text}
    if not file:
        raise HTTPException(status_code=400, detail="Upload file in field 'file' or pass form field 'text'")
    transcription = await transcribe_with_whisper(file)
    return {"text": transcription}

@app.post("/api/voice/tts")
async def api_voice_tts(payload: Dict[str, str]):
    """
    Accept JSON body { "text": "..." } and return audio/mpeg using ElevenLabs
    """
    text = payload.get("text") if isinstance(payload, dict) else None
    if not text:
        raise HTTPException(status_code=400, detail="text required in body")
    audio = await synthesize_elevenlabs(text)
    return StreamingResponse(content=iter([audio]), media_type="audio/mpeg")

# ---------- Agent core endpoint ----------
@app.post("/api/agent/query")
async def api_agent_query(body: AgentQuery):
    request_id = str(uuid.uuid4())
    logging.info(f"agent_query request_id={request_id} sessionId={body.sessionId} message={body.message}")
    session_id = ensure_session(body.sessionId)
    session = sessions[session_id]
    message = body.message

    # store user message
    session["messages"].append({"from": "user", "text": message, "ts": datetime.utcnow().isoformat()})

    # extract slots (LLM or fallback)
    session["slots"] = await extract_slots_with_openai(message, session["slots"])

    # required slots: startDate, endDate, guests
    required = ["startDate", "endDate", "guests"]
    missing = [k for k in required if not session["slots"].get(k)]
    if missing:
        ask = missing[0]
        if ask in ["startDate", "endDate"]:
            reply = "Could you tell me the check-in and check-out dates? (format YYYY-MM-DD)"
        else:
            reply = "How many guests will be staying?"
        session["messages"].append({"from": "agent", "text": reply, "ts": datetime.utcnow().isoformat()})
        logging.info(f"agent_query request_id={request_id} reply=ask_missing_{ask}")
        return {"replyText": reply, "sessionId": session_id, "slots": session["slots"]}

    # check availability (calls real API if configured; otherwise mock)
    try:
        availability = await check_availability(session["slots"].get("cottageId"), session["slots"]["startDate"], session["slots"]["endDate"], session["slots"].get("guests"))
    except HTTPException as he:
        raise he
    except Exception as e:
        logging.error(f"agent_query request_id={request_id} availability_error={e}")
        raise HTTPException(status_code=500, detail=str(e))

    if not availability.get("available"):
        reply = f"Sorry, the selected dates are not available for {availability.get('cottageDetails', {}).get('name', 'that cottage')}. Would you like different dates or another cottage?"
        session["messages"].append({"from": "agent", "text": reply, "ts": datetime.utcnow().isoformat()})
        logging.info(f"agent_query request_id={request_id} reply=unavailable")
        return {"replyText": reply, "sessionId": session_id, "availability": availability}

    # offer price and ask for confirmation
    reply = f"Good news — {availability['cottageDetails']['name']} is available for {availability['nights']} night(s). The total price is ₹{availability['price']}. Reply 'yes' to confirm the booking."
    session["messages"].append({"from": "agent", "text": reply, "ts": datetime.utcnow().isoformat()})
    logging.info(f"agent_query request_id={request_id} reply=offer_price")

    # if user already confirmed in this message, proceed to booking
    if any(tok in message.lower() for tok in ["yes", "confirm", "book", "please book"]):
        # ensure guestName and guestEmail exist
        if not session["slots"].get("guestName") or not session["slots"].get("guestEmail"):
            reply2 = "I need the guest name and email to complete the booking. What's the full name and email?"
            session["messages"].append({"from": "agent", "text": reply2, "ts": datetime.utcnow().isoformat()})
            logging.info(f"agent_query request_id={request_id} reply=ask_for_contact")
            return {"replyText": reply2, "sessionId": session_id, "slots": session["slots"]}

        payload = {
            "cottageId": session["slots"].get("cottageId") or availability["cottageDetails"]["id"],
            "startDate": session["slots"]["startDate"],
            "endDate": session["slots"]["endDate"],
            "guestName": session["slots"]["guestName"],
            "guestEmail": session["slots"]["guestEmail"],
            "phone": session["slots"].get("phone", None)
        }
        try:
            booking = await create_booking(payload)
            session["bookingDraft"] = booking
            reply3 = f"Done — your booking is confirmed. Booking ID: {booking['bookingId']}. Total: ₹{booking['totalPrice']}."
            session["messages"].append({"from": "agent", "text": reply3, "ts": datetime.utcnow().isoformat()})
            logging.info(f"agent_query request_id={request_id} reply=booking_confirmed bookingId={booking.get('bookingId')}")
            return {"replyText": reply3, "sessionId": session_id, "bookingSummary": booking}
        except HTTPException as he:
            if he.status_code == 409:
                reply4 = "Sorry — those dates were taken. Would you like me to suggest alternatives?"
                session["messages"].append({"from": "agent", "text": reply4, "ts": datetime.utcnow().isoformat()})
                logging.info(f"agent_query request_id={request_id} reply=conflict")
                return {"replyText": reply4, "sessionId": session_id}
            logging.error(f"agent_query request_id={request_id} booking_error={he.detail}")
            raise he
        except Exception as e:
            logging.error(f"agent_query request_id={request_id} booking_error={e}")
            raise HTTPException(status_code=500, detail=str(e))

    # default: return availability and prompt for confirmation
    return {"replyText": reply, "sessionId": session_id, "availability": availability}

# ---------- ElevenLabs tool endpoints for agent ----------
async def _verify_tool_auth(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    token = authorization.split(" ", 1)[1]
    if token != ORCHESTRATOR_TOOL_KEY:
        raise HTTPException(status_code=403, detail="Invalid tool token")
    return True

@app.post("/api/tools/booking/checkAvailability")
async def tool_check_availability(payload: dict, authorization: str = Header(None)):
    request_id = str(uuid.uuid4())
    logging.info(f"tool_check_availability request_id={request_id} payload={payload}")
    await _verify_tool_auth(authorization)

    cottageId = payload.get("cottageId")
    startDate = payload.get("startDate")
    endDate = payload.get("endDate")
    guests = payload.get("guests")

    if not startDate or not endDate:
        raise HTTPException(status_code=400, detail="startDate and endDate are required")

    try:
        availability = await check_availability(cottageId, startDate, endDate, guests)
        logging.info(f"tool_check_availability request_id={request_id} result={availability}")
        return availability
    except HTTPException as he:
        logging.error(f"tool_check_availability request_id={request_id} http_error={he.detail}")
        raise he
    except Exception as e:
        logging.error(f"tool_check_availability request_id={request_id} error={e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/tools/booking/createBooking")
async def tool_create_booking(payload: dict, authorization: str = Header(None)):
    request_id = str(uuid.uuid4())
    logging.info(f"tool_create_booking request_id={request_id} payload={payload}")
    await _verify_tool_auth(authorization)

    required = ["cottageId", "startDate", "endDate", "guestName", "guestEmail"]
    for k in required:
        if not payload.get(k):
            raise HTTPException(status_code=400, detail=f"{k} is required")

    try:
        booking = await create_booking(payload)
        logging.info(f"tool_create_booking request_id={request_id} bookingId={booking.get('bookingId')}")
        return booking
    except HTTPException as he:
        logging.error(f"tool_create_booking request_id={request_id} http_error={he.detail}")
        raise he
    except Exception as e:
        logging.error(f"tool_create_booking request_id={request_id} error={e}")
        raise HTTPException(status_code=500, detail=str(e))

# ---------- Run note ----------
# Start with: uvicorn app:app --reload --port 3000
# Expose with ngrok when you want ElevenLabs to call the tool endpoints:
# ngrok http 3000
