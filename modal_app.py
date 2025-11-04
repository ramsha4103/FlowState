import modal
import os
import subprocess
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uuid

# Modal app for Wav2Lip API
app = modal.App("wav2lip-api")

# Project directory - we'll copy everything into the Modal container
_script_dir = Path(__file__).parent.absolute()

# Build the container image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        "ffmpeg",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "libgomp1",
        "libglib2.0-0",
        "libsndfile1",
    )
    .pip_install(
        "torch==2.0.1",
        "torchvision==0.15.2",
        "fastapi==0.104.1",
        "uvicorn==0.24.0",
        "opencv-python==4.8.1.78",
        "opencv-contrib-python==4.8.1.78",
        "numpy==1.24.3",
        "pydub==0.25.1",
        "scipy==1.11.3",
        "tqdm==4.66.1",
        "librosa==0.10.1",
        "numba==0.58.1",
        "python-multipart==0.0.6",
    )
    .add_local_dir(
        str(_script_dir),
        "/root/wav2lip"
    )
)

# Persistent storage volumes
results_volume = modal.Volume.from_name(
    "wav2lip-results", create_if_missing=True
)
temp_volume = modal.Volume.from_name(
    "wav2lip-temp", create_if_missing=True
)

# GPU inference function - this is where the magic happens
@app.function(
    image=image,
    gpu="A100",  # Options: T4 (cheapest), A10G (recommended), A100 (fastest)
    volumes={
        "/results": results_volume,
        "/temp": temp_volume,
    },
    timeout=1800,  # 30 minutes timeout
)
def run_inference(
    face_video_bytes: bytes,
    audio_bytes: bytes,
    job_id: str,
    video_ext: str,
    audio_ext: str
) -> dict:
    """
    Run Wav2Lip inference on GPU
    
    Args:
        face_video_bytes: Video file bytes
        audio_bytes: Audio file bytes
        job_id: Unique job identifier
        video_ext: Video file extension
        audio_ext: Audio file extension
    
    Returns:
        dict with status and output path
    """
    import sys
    sys.path.insert(0, "/root/wav2lip")
    
    # Define output path
    output_filename = f"result_{job_id}.mp4"
    output_path = f"/results/{output_filename}"
    
    # Ensure temp directory exists
    os.makedirs("/temp", exist_ok=True)
    
    # Write uploaded files to temp directory
    face_video_path = f"/temp/input_video_{job_id}{video_ext}"
    audio_path = f"/temp/input_audio_{job_id}{audio_ext}"
    
    with open(face_video_path, "wb") as f:
        f.write(face_video_bytes)
    
    with open(audio_path, "wb") as f:
        f.write(audio_bytes)
    
    # Build the command
    # Use the TorchScript model
    checkpoint_path = "/root/wav2lip/checkpoints/Wav2Lip-SD-NOGAN.pt"
    
    if not os.path.exists(checkpoint_path):
        return {
            "status": "error",
            "message": f"Checkpoint not found at {checkpoint_path}"
        }
    
    print(f"Using checkpoint: {checkpoint_path}")
    
    command = [
        "python3",
        "/root/wav2lip/inference.py",
        "--checkpoint_path", checkpoint_path,
        "--face", face_video_path,
        "--audio", audio_path,
        "--outfile", output_path,
        "--pads", "-100", "30", "0", "0",  # negative top = crop forehead, more bottom for chin
    ]
    
    print(f"Running command: {' '.join(command)}")
    
    try:
        # Run the inference
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            cwd="/root/wav2lip"
        )
        
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        
        # Clean up temp input files
        if os.path.exists(face_video_path):
            os.remove(face_video_path)
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        # Commit the results volume to persist the output
        results_volume.commit()
        temp_volume.commit()
        
        return {
            "status": "done",
            "output": output_path,
            "output_filename": output_filename,
        }
    
    except subprocess.CalledProcessError as e:
        print(f"Error running inference: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        
        # Clean up temp files on error
        if os.path.exists(face_video_path):
            os.remove(face_video_path)
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        return {
            "status": "error",
            "message": f"Inference failed: {e.stderr}",
        }
    except Exception as e:
        print(f"Unexpected error: {e}")
        
        # Clean up temp files on error
        if os.path.exists(face_video_path):
            os.remove(face_video_path)
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        return {
            "status": "error",
            "message": f"Unexpected error: {str(e)}",
        }


# Create FastAPI app
web_app = FastAPI(title="Wav2Lip API", version="1.0.0")

# In-memory storage for job metadata (in production, use a database)
jobs_db = {}


@web_app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok"}


@web_app.post("/infer")
async def infer(
    face_video: UploadFile = File(
        ..., description="Video file containing the face"
    ),
    audio: UploadFile = File(
        ..., description="Audio file for lip-syncing"
    ),
):
    """
    Submit a new inference job
    
    Args:
        face_video: Video file with the face to animate
        audio: Audio file to sync with
    
    Returns:
        JSON with job_id
    """
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    try:
        # Read file contents
        video_content = await face_video.read()
        audio_content = await audio.read()
        
        # Get file extensions
        video_ext = os.path.splitext(face_video.filename)[1]
        audio_ext = os.path.splitext(audio.filename)[1]
        
        # Start the GPU function asynchronously with file bytes
        function_call = run_inference.spawn(
            video_content,
            audio_content,
            job_id,
            video_ext,
            audio_ext
        )
        
        # Store job metadata
        jobs_db[job_id] = {
            "function_call_id": function_call.object_id,
            "status": "running",
            "face_video": face_video.filename,
            "audio": audio.filename,
        }
        
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "message": "Job submitted successfully",
            }
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to submit job: {str(e)}"
        )


@web_app.get("/status/{job_id}")
async def get_status(job_id: str):
    """
    Check the status of an inference job
    
    Args:
        job_id: The unique job identifier
    
    Returns:
        JSON with status and output path (if done)
    """
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job_info = jobs_db[job_id]
    function_call_id = job_info["function_call_id"]
    
    try:
        # Try to get the function call from Modal
        function_call = modal.functions.FunctionCall.from_id(function_call_id)
        
        # Check if it's done
        try:
            result = function_call.get(timeout=0.1)
            
            # Job is complete
            if result.get("status") == "error":
                jobs_db[job_id]["status"] = "error"
                return {
                    "status": "error",
                    "job_id": job_id,
                    "message": result.get("message", "Unknown error"),
                }
            else:
                jobs_db[job_id]["status"] = "done"
                jobs_db[job_id]["output"] = result.get("output")
                
                return {
                    "status": "done",
                    "job_id": job_id,
                    "output": result.get("output"),
                    "output_filename": result.get("output_filename"),
                }
        
        except TimeoutError:
            # Job is still running
            return {
                "status": "running",
                "job_id": job_id,
            }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get job status: {str(e)}"
        )


@web_app.get("/download/{job_id}")
async def download_result(job_id: str):
    """
    Download the completed video
    
    Args:
        job_id: The unique job identifier
    
    Returns:
        Video file as download
    """
    from fastapi.responses import FileResponse
    
    filename = f"result_{job_id}.mp4"
    filepath = f"/results/{filename}"
    
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Video not found. Job may not be complete yet.")
    
    return FileResponse(
        filepath,
        media_type="video/mp4",
        filename=filename,
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@web_app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "Wav2Lip API",
        "version": "1.0.0",
        "endpoints": {
            "POST /infer": "Submit a new lip-sync job",
            "GET /status/{job_id}": "Check job status",
            "GET /download/{job_id}": "Download completed video",
            "GET /health": "Health check",
        }
    }


# Deploy the FastAPI app with Modal
@app.function(
    image=image,
    volumes={"/results": results_volume}
)
@modal.asgi_app()
def fastapi_app():
    return web_app

