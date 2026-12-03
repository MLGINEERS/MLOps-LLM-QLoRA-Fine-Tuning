import subprocess
import sys
import threading
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from llmFineTuner import logger
from llmFineTuner.constants import APP_HOST, APP_PORT
from llmFineTuner.pipeline.prediction import PredictionPipeline


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    level: Optional[str] = None
    style: Optional[str] = None
    max_new_tokens: Optional[int] = Field(None, ge=16, le=512)
    temperature: Optional[float] = Field(None, ge=0.0, le=1.5)
    top_p: Optional[float] = Field(None, gt=0.0, le=1.0)


class TrainingJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = "idle"
        self.started_at = None
        self.finished_at = None
        self.return_code = None
        self.logs = deque(maxlen=200)

    def snapshot(self) -> dict:
        return {
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "return_code": self.return_code,
            "logs": list(self.logs)[-40:],
        }

    def start(self, on_success) -> bool:
        with self.lock:
            if self.status == "running":
                return False
            self.status = "running"
            self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.finished_at = None
            self.return_code = None
            self.logs.clear()
        threading.Thread(target=self._run, args=(on_success,), daemon=True).start()
        return True

    def _run(self, on_success):
        process = subprocess.Popen(
            [sys.executable, "main.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            self.logs.append(line.rstrip())
        self.return_code = process.wait()
        self.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.status = "succeeded" if self.return_code == 0 else "failed"
        if self.return_code == 0:
            on_success()


predictor = PredictionPipeline()
training_job = TrainingJob()
templates = Jinja2Templates(directory="templates")


def warm_up():
    try:
        with predictor.lock:
            if not predictor.is_loaded:
                predictor.load()
    except Exception as e:
        logger.exception(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="ML & DL Q&A Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    config = predictor.config
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "levels": config.prompt.levels,
            "styles": config.styles,
            "default_level": config.prompt.default_level,
            "default_style": config.prompt.default_style,
            "max_new_tokens": config.max_new_tokens,
            "temperature": config.temperature,
        },
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": predictor.is_loaded}


@app.get("/model")
async def model_info():
    return predictor.info()


@app.post("/predict")
def predict(payload: PredictRequest):
    try:
        return predictor.predict(**payload.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Prediction failed, check the server logs")


@app.post("/train", status_code=202)
def train():
    if not training_job.start(on_success=predictor.unload):
        raise HTTPException(status_code=409, detail="Training is already running")
    return training_job.snapshot()


@app.get("/train/status")
def train_status():
    return training_job.snapshot()


@app.post("/reload")
def reload_model():
    predictor.unload()
    warm_up()
    return predictor.info()


if __name__ == "__main__":
    uvicorn.run("app:app", host=APP_HOST, port=APP_PORT)
