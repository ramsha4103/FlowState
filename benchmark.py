#!/usr/bin/env python3
"""
GPU Benchmark for Wav2Lip

Tests different GPU types and compares speed vs cost.

Usage:
    # Test one GPU
    python benchmark.py --video video.mov --audio audio.m4a --gpu T4
    
    # Test multiple GPUs (will pause between each to let you redeploy)
    python benchmark.py --video video.mov --audio audio.m4a --gpus T4 A10G A100
"""

import argparse
import json
import os
import time
import requests
from datetime import datetime


# Config
API_URL = os.getenv("WAV2LIP_API_URL", "https://your-username--wav2lip-api-fastapi-app.modal.run")

# Modal GPU pricing ($/second) - approximate, check modal.com/pricing for current rates
GPU_PRICES = {
    "T4": 0.0004,
    "L4": 0.0006,
    "A10G": 0.0012,
    "A100": 0.0036,
    "H100": 0.0083,
}


def submit_job(video_path, audio_path):
    """Upload files and get a job ID back"""
    print(f"📤 Uploading files...")
    
    start = time.time()
    
    with open(video_path, 'rb') as video, open(audio_path, 'rb') as audio:
        response = requests.post(
            f"{API_URL}/infer",
            files={
                'face_video': video,
                'audio': audio
            }
        )
    
    upload_time = time.time() - start
    job_id = response.json()['job_id']
    
    print(f"   ✅ Job ID: {job_id}")
    print(f"   ⏱️  Upload time: {upload_time:.1f}s")
    
    return job_id, upload_time


def wait_for_job(job_id, wait_time):
    """Wait for the job to finish processing"""
    print(f"⏳ Waiting {wait_time} seconds for processing...")
    
    for i in range(wait_time):
        if i % 10 == 0:
            print(f"   {i}s...", end=" ", flush=True)
        time.sleep(1)
    
    print("\n   ✅ Wait complete!")


def download_result(job_id, output_path):
    """Just show the download command (don't actually download)"""
    print(f"📥 Video ready for download!")
    print(f"   To download: curl -o {output_path} \"{API_URL}/download/{job_id}\"")
    
    return True


def benchmark_gpu(gpu_name, video_path, audio_path, wait_time):
    """Run one complete benchmark test"""
    
    print(f"\n{'='*70}")
    print(f"🎮 Testing: {gpu_name}")
    print(f"{'='*70}\n")
    
    # Submit job
    try:
        job_id, upload_time = submit_job(video_path, audio_path)
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        return None
    
    # Wait for processing
    start = time.time()
    wait_for_job(job_id, wait_time)
    processing_time = time.time() - start
    
    # Show download command (but don't actually download)
    output_file = f"result_{gpu_name}_{job_id[:8]}.mp4"
    download_result(job_id, output_file)
    
    # Calculate cost
    gpu_cost_per_sec = GPU_PRICES.get(gpu_name, 0)
    cost = processing_time * gpu_cost_per_sec
    
    # Return results
    return {
        "gpu": gpu_name,
        "job_id": job_id,
        "upload_time": upload_time,
        "processing_time": processing_time,
        "total_time": upload_time + processing_time,
        "cost_per_job": cost,
        "cost_per_1000": cost * 1000,
        "output_file": output_file,
        "timestamp": datetime.now().isoformat()
    }


def print_report(results):
    """Print the final comparison report"""
    
    print(f"\n{'='*70}")
    print(f"📊 BENCHMARK RESULTS")
    print(f"{'='*70}\n")
    
    successful = [r for r in results if r is not None]
    
    if not successful:
        print("No successful results!")
        return
    
    # Show performance table
    print(f"{'GPU':<10} {'Upload':<10} {'Process':<10} {'Total':<10} {'$/Job':<10}")
    print("-" * 70)
    
    for r in successful:
        print(f"{r['gpu']:<10} "
              f"{r['upload_time']:<10.1f} "
              f"{r['processing_time']:<10.1f} "
              f"{r['total_time']:<10.1f} "
              f"${r['cost_per_job']:<9.3f}")
    
    # Speedup comparison
    if len(successful) >= 2:
        print(f"\n{'='*70}")
        print("🚀 SPEEDUP COMPARISON")
        print(f"{'='*70}\n")
        
        # Use slowest as baseline
        baseline = max(successful, key=lambda x: x['processing_time'])
        
        for r in successful:
            speedup = baseline['processing_time'] / r['processing_time']
            print(f"{r['gpu']:<10} → {speedup:.2f}x faster than {baseline['gpu']}")
    
    # Cost analysis
    print(f"\n{'='*70}")
    print("💰 COST ANALYSIS")
    print(f"{'='*70}\n")
    
    print(f"{'GPU':<10} {'$/Job':<12} {'$/1000 Jobs':<15} {'$/Hour (active)':<15}")
    print("-" * 70)
    
    for r in successful:
        gpu = r['gpu']
        cost_job = r['cost_per_job']
        cost_1000 = r['cost_per_1000']
        cost_hour = GPU_PRICES.get(gpu, 0) * 3600
        
        print(f"{gpu:<10} ${cost_job:<11.3f} ${cost_1000:<14.2f} ${cost_hour:<14.2f}")
    
    # Save to JSON
    output_file = "benchmark_results.json"
    with open(output_file, 'w') as f:
        json.dump({
            "results": successful,
            "timestamp": datetime.now().isoformat()
        }, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Simple GPU benchmark for Wav2Lip")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--audio", required=True, help="Path to audio file")
    parser.add_argument("--gpu", help="Single GPU to test (e.g., T4)")
    parser.add_argument("--gpus", nargs="+", help="Multiple GPUs to test (e.g., T4 A10G A100)")
    parser.add_argument("--wait", type=int, default=120, help="Seconds to wait for processing (default: 120)")
    
    args = parser.parse_args()
    
    # Validate files exist
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        return 1
    
    if not os.path.exists(args.audio):
        print(f"❌ Audio not found: {args.audio}")
        return 1
    
    # Determine which GPUs to test
    if args.gpus:
        gpus = args.gpus
    elif args.gpu:
        gpus = [args.gpu]
    else:
        print("❌ Specify --gpu or --gpus")
        return 1
    
    print(f"""
🎬 Wav2Lip GPU Benchmark
========================

Video: {args.video}
Audio: {args.audio}
GPUs:  {', '.join(gpus)}
Wait:  {args.wait}s per GPU

Note: Before testing each GPU, make sure to:
  1. Edit modal_app.py and set gpu="..." to the one you want
  2. Run: modal deploy modal_app.py
  3. Then come back and continue

Ready!
    """)
    
    # Run benchmarks
    results = []
    
    for i, gpu in enumerate(gpus, 1):
        print(f"\n{'#'*70}")
        print(f"# GPU {i}/{len(gpus)}: {gpu}")
        print(f"{'#'*70}")
        
        if len(gpus) > 1:
            print(f"\n⚠️  Make sure modal_app.py is changed to gpu=\"{gpu}\"")
            print("Open another terminal and use 'python -m modal deploy modal_app.py'")
            input("Press Enter when ready...")
        
        result = benchmark_gpu(gpu, args.video, args.audio, args.wait)
        results.append(result)
        
        # Pause between tests
        if i < len(gpus):
            print("\n⏸️  Pausing 10 seconds...")
            time.sleep(10)
    
    # Print report
    print_report(results)
    
    print(f"\n✅ Benchmark complete!")
    return 0


if __name__ == "__main__":
    exit(main())

