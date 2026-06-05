from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import uuid
from video_processor import process_video

app = FastAPI(title="PalmGuard API")

@app.middleware("http")
async def add_cors_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "*"
    return response

@app.options("/{rest_of_path:path}")
async def preflight_handler(rest_of_path: str):
    return JSONResponse(
        content={},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        }
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "temp_uploads"
OUTPUT_DIR = "temp_outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.get("/")
async def root():
    return {"message": "PalmGuard API is running!"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/process")
async def process(file: UploadFile = File(...), mode: str = "blur"):
    if mode not in ["blur", "skin", "pixelate"]:
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid mode"},
            headers={"Access-Control-Allow-Origin": "*"}
        )

    filename = file.filename or "upload.mp4"
    ext = os.path.splitext(filename)[1].lower()
    allowed = [".mp4", ".mov", ".avi", ".mkv", ".webm"]
    if ext not in allowed:
        return JSONResponse(
            status_code=400,
            content={"detail": f"File type {ext} not supported"},
            headers={"Access-Control-Allow-Origin": "*"}
        )

    job_id = str(uuid.uuid4())
    input_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}_protected.mp4")

    try:
        contents = await file.read()
        with open(input_path, "wb") as f:
            f.write(contents)

        print(f"Processing: {filename} mode={mode}")
        success = process_video(input_path, output_path, mode)

        if not success:
            return JSONResponse(
                status_code=500,
                content={"detail": "Processing failed"},
                headers={"Access-Control-Allow-Origin": "*"}
            )

        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename=f"protected_{filename}",
            headers={"Access-Control-Allow-Origin": "*"}
        )

    except Exception as e:
        print(f"ERROR: {e}")
        return JSONResponse(
            status_code=500,
            content={"detail": str(e)},
            headers={"Access-Control-Allow-Origin": "*"}
        )

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)