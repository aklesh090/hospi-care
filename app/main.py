"""FastAPI entrypoint for Hospicare Voice Receptionist."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from pipecat.transports.smallwebrtc.connection import IceServer
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from app.agent.echo_bot import run_echo_bot
from app.agent.voice_pipeline import run_voice_bot
from app.config import BASE_DIR, get_settings
from app.providers.db import get_session_factory, init_db
from hospital_api import service
from hospital_api.models import CallbackRequest, Handoff, ImprovementProposal
from hospital_api.router import router as hospital_router
from improve import loop as improve_loop

WEB_DIR = BASE_DIR / "web"

small_webrtc_handler = SmallWebRTCRequestHandler(
    ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")]
)
_active_bot_tasks: set[asyncio.Task[Any]] = set()


class OfferPayload(BaseModel):
    sdp: str
    type: str
    pc_id: str | None = None
    restart_pc: bool | None = None
    request_data: Any | None = None


class IceCandidatePayload(BaseModel):
    candidate: str
    sdp_mid: str = Field(default="0", alias="sdpMid")
    sdp_mline_index: int = Field(default=0, alias="sdpMLineIndex")

    model_config = {"populate_by_name": True}


class PatchPayload(BaseModel):
    pc_id: str
    candidates: list[IceCandidatePayload]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    engine = get_session_factory(settings.database_url).kw["bind"]
    init_db(engine)
    logger.info(f"Hospicare server starting (APP_MODE={settings.app_mode})")
    yield
    await small_webrtc_handler.close()
    for t in list(_active_bot_tasks):
        t.cancel()
    if _active_bot_tasks:
        await asyncio.gather(*_active_bot_tasks, return_exceptions=True)


app = FastAPI(title="Hospicare Voice Receptionist", lifespan=lifespan)
app.include_router(hospital_router)


@app.get("/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "app_mode": settings.app_mode,
        "stt_provider": settings.stt_provider,
        "llm_provider": settings.llm_provider,
        "tts_provider": settings.tts_provider,
    }


@app.get("/")
async def call_page():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Call page not found")
    return FileResponse(index_path)


@app.get("/operator")
async def operator_page():
    op_path = WEB_DIR / "operator.html"
    if not op_path.exists():
        raise HTTPException(status_code=404, detail="Operator page not found")
    return FileResponse(op_path)


@app.get("/appointments")
async def appointments_page():
    appt_path = WEB_DIR / "appointments.html"
    if not appt_path.exists():
        raise HTTPException(status_code=404, detail="Appointments page not found")
    return FileResponse(appt_path)


@app.get("/api/appointments")
async def list_appointments_api(
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
):
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        return service.list_all_appointments(db, status=status, search=search)


@app.post("/api/appointments/{appointment_id}/cancel")
async def cancel_appointment_api(appointment_id: int):
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        res = service.admin_update_appointment_status(db, appointment_id, "cancelled")
        db.commit()
        if res["status"] != "ok":
            raise HTTPException(status_code=404, detail="Appointment not found")
        return res


@app.post("/api/appointments/{appointment_id}/complete")
async def complete_appointment_api(appointment_id: int):
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        res = service.admin_update_appointment_status(db, appointment_id, "completed")
        db.commit()
        if res["status"] != "ok":
            raise HTTPException(status_code=404, detail="Appointment not found")
        return res


@app.get("/api/operator/state")
async def operator_state():
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        handoffs = db.query(Handoff).order_by(Handoff.id.desc()).limit(25).all()
        callbacks = db.query(CallbackRequest).order_by(CallbackRequest.id.desc()).limit(25).all()
        proposals = db.query(ImprovementProposal).order_by(ImprovementProposal.id.desc()).limit(25).all()
        return {
            "handoffs": [
                {
                    "id": h.id,
                    "call_id": h.call_id,
                    "patient_name": h.patient_name or "",
                    "patient_age": h.patient_age,
                    "masked_phone": h.patient_phone or "",
                    "switch_reason": h.switch_reason or "",
                    "problem_summary": h.problem_summary or "",
                    "summary": h.summary,
                    "status": h.status,
                    "created_at": h.created_at.isoformat(),
                }
                for h in handoffs
            ],
            "callbacks": [
                {
                    "id": c.id,
                    "call_id": c.call_id,
                    "masked_phone": service.mask_phone(c.phone) if c.phone else "",
                    "summary": c.summary,
                    "created_at": c.created_at.isoformat(),
                }
                for c in callbacks
            ],
            "proposals": [
                {
                    "id": p.id,
                    "theme": p.theme,
                    "proposal": p.proposal,
                    "status": p.status,
                    "config_version": p.config_version,
                }
                for p in proposals
            ],
            "mock_otps": [],
        }


@app.post("/api/operator/handoffs/{handoff_id}/accept")
async def operator_accept_handoff(handoff_id: int):
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        res = service.accept_handoff(db, handoff_id)
        db.commit()
        if res["status"] != "ok":
            raise HTTPException(status_code=404, detail="Handoff not found")
        return res


@app.post("/api/operator/improve/run")
async def operator_run_improve():
    created = improve_loop.run_improvement_cycle()
    return {"status": "ok", "proposals_created": created}


@app.post("/api/operator/proposals/{proposal_id}/approve")
async def operator_approve_proposal(proposal_id: int):
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        res = improve_loop.approve_proposal(db, proposal_id)
        if not res:
            raise HTTPException(status_code=404, detail="Proposal not found")
        db.commit()
        return {"status": "ok", "data": res}


@app.post("/api/operator/proposals/{proposal_id}/reject")
async def operator_reject_proposal(proposal_id: int):
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        res = improve_loop.reject_proposal(db, proposal_id)
        if not res:
            raise HTTPException(status_code=404, detail="Proposal not found")
        db.commit()
        return {"status": "ok", "data": res}


@app.post("/api/operator/config/rollback")
async def operator_rollback_config():
    res = improve_loop.rollback_active_config()
    return {"status": "ok", "data": res}


@app.post("/api/offer")
async def webrtc_offer(payload: OfferPayload):
    """Handle WebRTC SDP offer and launch Pipecat call pipeline."""
    settings = get_settings()
    caller_phone = (
        payload.request_data.get("caller_phone")
        if isinstance(payload.request_data, dict)
        else None
    )

    async def webrtc_connection_callback(connection):
        coro = (
            run_echo_bot(connection)
            if settings.app_mode == "echo"
            else run_voice_bot(connection, caller_phone=caller_phone)
        )
        task = asyncio.create_task(coro)
        _active_bot_tasks.add(task)
        task.add_done_callback(_active_bot_tasks.discard)

    req = SmallWebRTCRequest(
        sdp=payload.sdp,
        type=payload.type,
        pc_id=payload.pc_id,
        restart_pc=payload.restart_pc,
        request_data=payload.request_data,
    )
    answer = await small_webrtc_handler.handle_web_request(
        request=req,
        webrtc_connection_callback=webrtc_connection_callback,
    )
    return JSONResponse(answer)


@app.patch("/api/offer")
async def webrtc_ice_patch(payload: PatchPayload):
    """Handle trickle ICE candidate patches from the browser."""
    candidates = [
        IceCandidate(
            candidate=c.candidate.removeprefix("candidate:") if c.candidate else "",
            sdp_mid=c.sdp_mid,
            sdp_mline_index=c.sdp_mline_index,
        )
        for c in payload.candidates
    ]
    req = SmallWebRTCPatchRequest(pc_id=payload.pc_id, candidates=candidates)
    await small_webrtc_handler.handle_patch_request(req)
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=7860, reload=False)
