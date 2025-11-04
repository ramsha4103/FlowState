# Wav2Lip Modal API

Deploy Wav2Lip as a REST API on Modal with GPU acceleration.

## Setup

1. **Add to `.gitignore`** (to keep your secrets safe):
   ```
   *.env
   benchmark_results.json
   result_*.mp4
   ```

2. **Set your API URL**:
   ```bash
   export WAV2LIP_API_URL="https://your-url.modal.run"
   ```
   Or edit `benchmark.py` line 24 directly (just don't commit it!)

## Quick Start

1. **Install Modal**
   ```bash
   pip install modal
   modal setup  # authenticate with your Modal account
   ```

2. **Deploy**
   ```bash
   modal deploy modal_app.py
   ```
   
   You'll get a URL like: `https://yourname--wav2lip-api-fastapi-app.modal.run`

3. **Test it**
   ```bash
   curl -X POST "YOUR_URL/infer" \
     -F "face_video=@video.mp4" \
     -F "audio=@audio.wav"
   ```

## API Endpoints

### `POST /infer`
Upload a video and audio file to generate lip-synced output.

**Parameters:**
- `face_video` - video file with the face
- `audio` - audio file to sync

**Returns:**
```json
{
  "job_id": "abc-123-xyz",
  "message": "Job submitted successfully"
}
```

### `GET /status/{job_id}`
Check if your job is done.

**Returns (when running):**
```json
{
  "status": "running",
  "job_id": "abc-123-xyz"
}
```

**Returns (when complete):**
```json
{
  "status": "done",
  "job_id": "abc-123-xyz",
  "output": "/results/result_abc-123-xyz.mp4",
  "output_filename": "result_abc-123-xyz.mp4"
}
```

### `GET /download/{job_id}`
Download the processed video directly.

### `GET /health`
Health check - returns `{"status": "ok"}`

## Configuration

### Change GPU Type
Edit `modal_app.py` line 59:
```python
gpu="T4",    # Cheapest, ~2 min for 10sec video
gpu="A10G",  # Balanced, ~1 min for 10sec video (recommended)
gpu="A100",  # Fastest, ~45 sec for 10sec video
```

Then redeploy: `modal deploy modal_app.py`

### GPU Pricing (approximate)
- T4: $0.0004/sec ($1.44/hour)
- A10G: $0.0012/sec ($4.32/hour) 
- A100: $0.0036/sec ($12.96/hour)

You only pay when the GPU is processing.

## Benchmark Different GPUs

First, set your API URL as an environment variable (or edit `benchmark.py` line 24):

```bash
export WAV2LIP_API_URL="https://your-username--wav2lip-api-fastapi-app.modal.run"
```

Test performance across different GPU types:

```bash
python benchmark.py --video video.mp4 --audio audio.wav --gpu T4 --wait 120
```

This will show you:
- Upload time
- Processing time
- Cost per job
- Cost per 1000 jobs

For multiple GPUs (it will pause and ask you to redeploy between tests):
```bash
python benchmark.py --video video.mp4 --audio audio.wav --gpus T4 A10G A100 --wait 90
```

## Python Example

```python
import requests
import time

API_URL = "https://your-url.modal.run"

# Submit job
with open("video.mp4", "rb") as video, open("audio.wav", "rb") as audio:
    response = requests.post(f"{API_URL}/infer", files={
        "face_video": video,
        "audio": audio
    })

job_id = response.json()["job_id"]

# Wait for completion
while True:
    status = requests.get(f"{API_URL}/status/{job_id}").json()
    if status["status"] == "done":
        print(f"Done! Output: {status['output']}")
        break
    time.sleep(10)

# Download result
with open("result.mp4", "wb") as f:
    result = requests.get(f"{API_URL}/download/{job_id}")
    f.write(result.content)
```

## Storage

Results are saved in Modal volumes:
- `wav2lip-results` - output videos
- `wav2lip-temp` - temporary files

Check your volumes: `modal volume ls wav2lip-results`

## Troubleshooting

**Jobs timing out?**
- Use a faster GPU (A10G or A100)
- Increase timeout in `modal_app.py` (line 64)

**Out of memory?**
- Use a larger GPU
- The face bounding box padding can be adjusted in `modal_app.py` line 125

**Deployment failed?**
- Make sure your checkpoint file exists in `checkpoints/`
- Try: `modal app logs wav2lip-api` to see errors

## View Logs

```bash
modal app logs wav2lip-api
```

## Local Testing

Test without deploying to production:
```bash
modal serve modal_app.py
```

This gives you a temporary dev URL with hot reloading.

## Credits

Built with [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) and deployed on [Modal](https://modal.com).
