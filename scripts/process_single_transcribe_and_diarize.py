#!/usr/bin/env python3
"""
Unified transcription with speaker diarization.
Supports: WhisperX (local), WhisperX Cloud (Replicate), AssemblyAI.
"""

import sys
import os
import argparse
import time
from pathlib import Path

# Import shared utilities
from common import (Colors, success, failure, skip, validate_api_key,
                    cleanup_gpu_memory,
                    ensure_nvidia_lib_path,
                    check_local_resources)


# ============================================================================
# Utility Functions
# ============================================================================


def format_timestamp(seconds):
    """
    Format seconds into MM:SS or H:MM:SS format (rounded to nearest second).
    
    Args:
        seconds: Time in seconds (float or int)
    
    Returns:
        Formatted timestamp string like "00:00", "01:23", or "1:02:34"
    """
    total_seconds = round(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


def merge_consecutive_speaker_segments(segments, speaker_key="speaker"):
    """
    Merge consecutive segments from the same speaker into single paragraphs.
    
    Args:
        segments: List of segment dicts with 'speaker', 'start', 'text' keys
        speaker_key: Key name for speaker in segments (default: 'speaker')
    
    Returns:
        List of merged segment dicts, each representing a continuous speaker turn
    """
    if not segments:
        return []
    
    merged = []
    current_speaker = None
    current_start = None
    current_texts = []
    
    for segment in segments:
        speaker = segment.get(speaker_key, "UNKNOWN")
        text = segment.get("text", "").strip()
        start_time = segment.get("start", 0)
        
        if not text:
            continue
        
        if speaker != current_speaker:
            # Save previous speaker's accumulated text
            if current_speaker is not None and current_texts:
                merged.append({
                    'speaker': current_speaker,
                    'start': current_start,
                    'text': ' '.join(current_texts)
                })
            # Start new speaker
            current_speaker = speaker
            current_start = start_time
            current_texts = [text]
        else:
            # Same speaker, accumulate text
            current_texts.append(text)
    
    # Don't forget the last speaker
    if current_speaker is not None and current_texts:
        merged.append({
            'speaker': current_speaker,
            'start': current_start,
            'text': ' '.join(current_texts)
        })
    
    return merged


def save_transcript_files(output_dir, basename, service_name, segments, speaker_key="speaker"):
    """
    Save transcript as markdown with timestamps.
    Consecutive segments from the same speaker are merged into paragraphs.
    Format: **[MM:SS] SPEAKER_XX:** text

    Args:
        output_dir: Directory to save files
        basename: Base filename without extension
        service_name: Name of transcription service (whisperx, deepgram, etc.)
        segments: List of segment dicts with 'speaker', 'start', 'text' keys
        speaker_key: Key name for speaker in segments (default: 'speaker')

    Returns:
        Path object for the .md file
    """
    # Create episode-specific subdirectory, but avoid nesting if output_dir already ends with basename
    output_dir_path = Path(output_dir)
    if output_dir_path.name == basename:
        episode_dir = output_dir_path
    else:
        episode_dir = output_dir_path / basename
    episode_dir.mkdir(parents=True, exist_ok=True)

    # Merge consecutive segments from same speaker into paragraphs
    merged_segments = merge_consecutive_speaker_segments(segments, speaker_key)
    
    # Save markdown version (WITH timestamps)
    # Format: **[MM:SS] SPEAKER_XX:** text
    md_path = episode_dir / f"{basename}_{service_name}.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        for segment in merged_segments:
            speaker = segment['speaker']
            start_time = segment['start']
            text = clean_text(segment['text'])
            timestamp = format_timestamp(start_time)
            if text:
                f.write(f"**[{timestamp}] {speaker}:** {text}\n\n")
    
    return md_path


def clean_text(text):
    """
    Clean up text by removing spaces before punctuation marks.
    
    Args:
        text: Raw text that may have spaces before punctuation
    
    Returns:
        Cleaned text with spaces before punctuation removed
    """
    import re
    # Remove spaces before punctuation marks (. , ! ? : ; ' ")
    text = re.sub(r'\s+([.,!?;:\'\"])', r'\1', text)
    return text


def save_raw_transcript_from_text(output_dir, basename, service_name, formatted_text):
    """
    Save pre-formatted transcript text as markdown with timestamps.
    Consecutive segments from the same speaker are merged into paragraphs.
    Format: **[MM:SS] SPEAKER_XX:** text

    Args:
        output_dir: Directory to save files
        basename: Base filename without extension
        service_name: Name of transcription service
        formatted_text: Pre-formatted text with speaker labels and timestamps
                       Format: "SPEAKER_XX:\n[123.4s] text\n[125.0s] more text\n"

    Returns:
        Path object for the .md file
    """
    import re

    # Create episode-specific subdirectory, but avoid nesting if output_dir already ends with basename
    output_dir_path = Path(output_dir)
    if output_dir_path.name == basename:
        episode_dir = output_dir_path
    else:
        episode_dir = output_dir_path / basename
    episode_dir.mkdir(parents=True, exist_ok=True)
    
    # Parse the formatted text into segments
    # Format: SPEAKER_XX: header, then [XXX.Xs] text lines
    segments = []
    current_speaker = None
    
    for line in formatted_text.split('\n'):
        line = line.strip()
        if not line:
            continue
        
        # Check for speaker header: "SPEAKER_XX:"
        speaker_match = re.match(r'^(SPEAKER_\d+):$', line)
        if speaker_match:
            current_speaker = speaker_match.group(1)
            continue
        
        # Check for timestamped line: "[XXX.Xs] text"
        time_match = re.match(r'^\[([\d.]+)s\]\s*(.+)', line)
        if time_match and current_speaker:
            timestamp_seconds = float(time_match.group(1))
            text = time_match.group(2).strip()
            if text:
                segments.append({
                    'speaker': current_speaker,
                    'start': timestamp_seconds,
                    'text': text
                })
    
    # Merge consecutive segments from same speaker into paragraphs
    merged_segments = merge_consecutive_speaker_segments(segments)
    
    # Save markdown version (WITH timestamps)
    # Format: **[MM:SS] SPEAKER_XX:** text
    md_path = episode_dir / f"{basename}_{service_name}.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        for segment in merged_segments:
            timestamp = format_timestamp(segment['start'])
            text = clean_text(segment['text'])
            f.write(f"**[{timestamp}] {segment['speaker']}:** {text}\n\n")
    
    return md_path


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker diarization using multiple providers",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument(
        "--transcribers",
        required=True,
        help="Comma-separated list of transcription services (whisperx,whisper-cpp,whisperx-cloud,assemblyai)"
    )
    parser.add_argument("--output-dir", default="intermediates", help="Output directory")
    parser.add_argument("--force", action="store_true", help="Reprocess even if output exists")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU for WhisperX (disables GPU)")
    parser.add_argument(
        "--allow-low-mem",
        action="store_true",
        help="Proceed on boxes below the 32 GB local-mode RAM baseline (default: hard-fail)",
    )
    
    args = parser.parse_args()
    
    # Validate audio file
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
        sys.exit(1)
    
    # Parse transcribers
    transcribers = [t.strip() for t in args.transcribers.split(',')]
    valid_transcribers = {'whisperx', 'whisper-cpp', 'whisperx-cloud', 'assemblyai'}
    
    for transcriber in transcribers:
        if transcriber not in valid_transcribers:
            print(f"Error: Unknown transcriber '{transcriber}'")
            print(f"Valid options: {', '.join(sorted(valid_transcribers))}")
            sys.exit(1)
    
    print("="*70)
    print("Unified Transcription Pipeline")
    print("="*70)
    print(f"Audio file: {audio_path}")
    print(f"Transcribers: {', '.join(transcribers)}")
    print(f"Output directory: {args.output_dir}")
    print("="*70)
    print()
    
    # Process each transcriber
    pipeline_start = time.time()
    results = []
    skipped = 0
    
    for i, transcriber in enumerate(transcribers, 1):
        print(f"[{i}/{len(transcribers)}] Transcribing with {transcriber}...")
        print("-" * 70)
        
        transcriber_start = time.time()
        
        # Check API keys using utility
        skip_reason = None
        if transcriber == 'assemblyai':
            _, skip_reason = validate_api_key('ASSEMBLYAI_API_KEY')
        elif transcriber in ('whisperx', 'whisper-cpp'):
            _, skip_reason = validate_api_key('HF_TOKEN')
        elif transcriber == 'whisperx-cloud':
            _, skip_reason = validate_api_key('REPLICATE_API_TOKEN')
        
        if skip_reason:
            print(skip(f"{transcriber}: {skip_reason}"))
            results.append((transcriber, None, 'skipped'))
            skipped += 1
            print()
            continue

        # Skip transcribers whose output already exists (unless --force)
        expected_path = Path(args.output_dir) / audio_path.stem / f"{audio_path.stem}_{transcriber}.md"
        if expected_path.exists() and not args.force:
            print(skip(f"{transcriber}: output already exists ({expected_path}); use --force to reprocess"))
            results.append((transcriber, expected_path, 'skipped'))
            skipped += 1
            print()
            continue
        
        try:
            if transcriber == 'whisperx':
                output_path = transcribe_whisperx(
                    str(audio_path),
                    args.output_dir,
                    args.force_cpu,
                    args.allow_low_mem,
                )
            elif transcriber == 'whisper-cpp':
                output_path = transcribe_whisper_cpp(
                    str(audio_path),
                    args.output_dir,
                    args.force_cpu,
                    args.allow_low_mem,
                )
            elif transcriber == 'whisperx-cloud':
                output_path = transcribe_whisperx_cloud(str(audio_path), args.output_dir)
            elif transcriber == 'assemblyai':
                output_path = transcribe_assemblyai(str(audio_path), args.output_dir)
            
            elapsed = time.time() - transcriber_start
            results.append((transcriber, output_path, 'success', elapsed))
            print(success(f"{transcriber} complete ({elapsed:.1f}s): {output_path}"))
            
        except Exception as e:
            elapsed = time.time() - transcriber_start
            print(failure(f"{transcriber} failed ({elapsed:.1f}s): {e}"))
            results.append((transcriber, None, 'failed', elapsed))
        
        print()
    
    # Summary
    pipeline_elapsed = time.time() - pipeline_start
    
    print("="*70)
    print("Transcription Summary")
    print("="*70)
    successful = sum(1 for r in results if len(r) > 2 and r[2] == 'success')
    failed = sum(1 for r in results if len(r) > 2 and r[2] == 'failed')
    
    print(f"Total: {len(results)}")
    print(success(f"Successful: {successful}") if successful > 0 else f"Successful: 0")
    if failed > 0:
        print(failure(f"Failed: {failed}"))
    if skipped > 0:
        print(skip(f"Skipped: {skipped}"))
    print(f"Total time: {pipeline_elapsed:.1f}s ({pipeline_elapsed/60:.1f}min)")
    print()
    
    if successful > 0:
        print("Output files:")
        for result in results:
            if len(result) >= 3 and result[2] == 'success':
                transcriber, path = result[0], result[1]
                elapsed = result[3] if len(result) > 3 else 0
                print(f"  {transcriber}: {path} ({elapsed:.1f}s)")
    
    # Exit with error if all failed
    if successful == 0:
        print(failure("\nError: All transcriptions failed"))
        sys.exit(1)


# ============================================================================
# Shared diarization + device helpers (used by whisperx and whisper-cpp)
# ============================================================================

def _apply_pyannote_torch_compat():
    """Apply PyTorch>=2.6 torch.load compat patch before importing pyannote.

    pyannote checkpoints reference OmegaConf classes that PyTorch's
    weights_only=True default (2.6+) refuses to unpickle. Idempotent.
    """
    import torch
    from packaging.version import Version
    torch_version = Version(torch.__version__.split("+")[0])

    if torch_version >= Version("2.6.0") and not hasattr(torch, '_whisperx_patched'):
        _orig_torch_load = torch.load
        def _torch_load_compat(*args, **kwargs):
            kwargs["weights_only"] = False
            return _orig_torch_load(*args, **kwargs)
        torch.load = _torch_load_compat
        torch._whisperx_patched = True
        print("  ⚠ PyTorch>=2.6: patched torch.load for pyannote compatibility")


def _pick_accelerator(force_cpu=False):
    """Vendor-neutral accelerator pick: cuda (NVIDIA/ROCm), mps, xpu, or cpu."""
    import torch
    if force_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA CUDA or AMD ROCm (both surface as torch.cuda)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _pyannote_diarize(diarize_source, hf_token, device):
    """Run pyannote speaker-diarization-3.1 and return a (start, end, speaker) list.

    diarize_source must be a 16 kHz mono WAV path (compressed input should be
    converted by the caller; see _to_16k_mono_wav).
    """
    import warnings
    import torch
    from pyannote.audio import Pipeline

    warnings.filterwarnings('ignore', category=UserWarning,
                          module='pyannote.audio.utils.reproducibility',
                          message='.*TensorFloat-32.*')

    diarize_model = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token
    ).to(torch.device(device))  # cuda/rocm, mps (Apple), xpu (Intel), or cpu

    diarize_segments = diarize_model(diarize_source)

    # Extract annotation from pipeline output (may be wrapped in DiarizeOutput)
    if hasattr(diarize_segments, 'speaker_diarization'):
        annotation = diarize_segments.speaker_diarization
    elif hasattr(diarize_segments, 'itertracks'):
        annotation = diarize_segments
    else:
        annotation = diarize_segments.get('diarization', diarize_segments)

    diarize_list = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        diarize_list.append({
            'start': segment.start,
            'end': segment.end,
            'speaker': speaker
        })
    return diarize_list


def _to_16k_mono_wav(audio_path):
    """Convert compressed audio to a 16 kHz mono WAV; returns (path, temp_file_or_None).

    Returns the original path unchanged when no conversion is needed.
    The caller is responsible for deleting the temp file when it is not None.
    """
    import tempfile
    audio_path_obj = Path(audio_path)
    if audio_path_obj.suffix.lower() == '.wav':
        return audio_path, None

    temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_wav.close()
    cmd = ['ffmpeg', '-i', str(audio_path), '-ar', '16000', '-ac', '1', '-y', temp_wav.name]
    try:
        import subprocess as _sp
        _sp.run(cmd, check=True, capture_output=True)
        return temp_wav.name, temp_wav
    except Exception:
        if temp_wav:
            os.unlink(temp_wav.name)
        raise


def _assign_speakers_by_overlap(segments, diarize_list):
    """Assign each transcript segment the diarization speaker with max overlap.

    NOTE: We deliberately use segment-level overlap matching (not word-level)
    because whisperx.assign_word_speakers() corrupts text by replacing words
    with '!!!' during word-level speaker reconstruction. This preserves the
    original text perfectly.
    """
    for seg in segments:
        seg_start = seg.get("start", 0)
        seg_end = seg.get("end", 0)
        best_speaker = "SPEAKER_00"
        best_overlap = 0
        for d in diarize_list:
            overlap = min(seg_end, d["end"]) - max(seg_start, d["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = d["speaker"]
        seg["speaker"] = best_speaker
    return segments


def transcribe_whisperx(audio_path, output_dir, force_cpu=False, allow_low_mem=False):
    """WhisperX local transcription with speaker diarization."""
    import time
    import subprocess
    import tempfile
    import warnings
    import pandas as pd
    import gc

    # Hard gate: refuse on boxes below the local-mode hardware baseline
    check_local_resources(force_cpu=force_cpu, allow_low_mem=allow_low_mem)

    # CUDA library path setup for pip-installed NVIDIA packages
    ensure_nvidia_lib_path()

    # Apply the PyTorch>=2.6 compat patch before importing whisperx/pyannote
    _apply_pyannote_torch_compat()
    import torch
    import whisperx

    # TF32 settings - PyTorch 2.9+ uses new API (CUDA/ROCm only)
    from packaging.version import Version
    torch_version = Version(torch.__version__.split("+")[0])
    if torch.cuda.is_available():
        if torch_version >= Version("2.9.0"):
            torch.backends.cudnn.conv.fp32_precision = 'tf32'
            torch.backends.cuda.matmul.fp32_precision = 'tf32'
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # ========================================================================
    # GPU CLEANUP - Clears PyTorch cache to free VRAM
    # ========================================================================
    cleanup_gpu_memory(force_cpu)
    if torch.cuda.is_available() and not force_cpu:
        print("  ✓ GPU memory cleared")

    # Get HuggingFace token (pyannote diarization)
    hf_token = os.environ.get('HF_TOKEN')
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable not set")

    # Vendor-neutral device: CUDA/ROCm, Apple Metal (MPS), Intel XPU, CPU.
    # CTranslate2 supports cuda/cpu only; on MPS/XPU the ASR pass runs on
    # CPU while pyannote diarization still uses the accelerator.
    device = _pick_accelerator(force_cpu)
    asr_device = device if device in ("cuda", "cpu") else "cpu"
    if device not in ("cuda", "cpu") and not force_cpu:
        print(f"  ⚠ Whisper/CTranslate2 does not support '{device}'; ASR will run on CPU (diarization still uses {device})")

    model_name = "large-v3"
    language = os.environ.get("WHISPERX_LANGUAGE") or None  # None = auto-detect
    compute_type = "float16" if asr_device == "cuda" else "int8"
    batch_size = 32 if asr_device == "cuda" else 8
    
    print(f"  Device: {device} (ASR on {asr_device})")
    print(f"  Model: {model_name}")
    print(f"  Compute type: {compute_type}")
    print(f"  Batch size: {batch_size}")
    
    start = time.time()
    
    # Step 1: Transcribe with OOM retry
    print("  → Transcribing...")
    
    model = None
    model_a = None
    audio = None
    result = None

    try:
        print("  → Loading model...")
        model = whisperx.load_model(model_name, asr_device, compute_type=compute_type, language=language)
        print("  → Model loaded successfully")
        print("  → Loading audio...")
        audio = whisperx.load_audio(audio_path)
        print("  → Audio loaded successfully")
        result = model.transcribe(audio, batch_size=batch_size, language=language)
        
        # NOTE: We skip whisperx.align() entirely. Alignment drops most segments
        # on some audio files and produces hallucinated filler text ("you", "Thank you").
        # Since we now use segment-level speaker matching (not word-level), alignment
        # is unnecessary. Raw transcription segments have correct timestamps already.
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and asr_device == "cuda":
            print(f"  ⚠ OOM with batch_size={batch_size}, retrying with batch_size=4...")

            # Clear memory and retry - now using gentle cleanup
            if model is not None:
                del model
                model = None
            if model_a is not None:
                del model_a
                model_a = None
            cleanup_gpu_memory(force_cpu)  # Clear GPU memory
            time.sleep(3)

            # Retry with smaller batch size
            try:
                print("  → Loading model (retry with batch_size=4)...")
                model = whisperx.load_model(model_name, asr_device, compute_type=compute_type, language=language)
                if audio is None:
                    audio = whisperx.load_audio(audio_path)
                result = model.transcribe(audio, batch_size=4, language=language)
                # Skip alignment (see note above)
            except RuntimeError as e2:
                print(f"  ⚠ Still OOM with batch_size=4, retrying with batch_size=1...")
                
                # Clear memory again
                if model is not None:
                    del model
                    model = None
                if model_a is not None:
                    del model_a
                    model_a = None
                cleanup_gpu_memory(force_cpu)
                time.sleep(3)
                
                # Final retry with batch_size=1
                print("  → Loading model (final retry with batch_size=1)...")
                model = whisperx.load_model(model_name, asr_device, compute_type=compute_type, language=language)
                if audio is None:
                    audio = whisperx.load_audio(audio_path)
                result = model.transcribe(audio, batch_size=1, language=language)
                # Skip alignment (see note above)
        else:
            raise
    
    # Verify we have a result before proceeding
    if result is None:
        raise RuntimeError("Transcription failed - no result obtained")
    
    # Step 2: Diarize with pyannote (shared helper)
    print("  → Diarizing...")
    audio_path_obj = Path(audio_path)
    diarize_path, temp_wav = _to_16k_mono_wav(audio_path)
    
    try:
        diarize_list = _pyannote_diarize(diarize_path, hf_token, device)

        # Step 3: Assign speakers via segment-level overlap (shared helper)
        print("  → Assigning speakers (segment-level matching)...")
        result_with_speakers = result
        _assign_speakers_by_overlap(result_with_speakers["segments"], diarize_list)
        
        # Count speakers
        speakers = set()
        for segment in result_with_speakers["segments"]:
            if "speaker" in segment:
                speakers.add(segment["speaker"])
        
        print(f"  → Detected {len(speakers)} speakers")

        # Create output directory (avoid nesting if output_dir already ends with episode name)
        output_dir_path = Path(output_dir)
        if output_dir_path.name == audio_path_obj.stem:
            episode_dir = output_dir_path
        else:
            episode_dir = output_dir_path / audio_path_obj.stem
        episode_dir.mkdir(parents=True, exist_ok=True)

        output_path = save_transcript_files(
            output_dir,
            audio_path_obj.stem,
            "whisperx",
            result_with_speakers["segments"]
        )

        elapsed = time.time() - start
        print(f"  → Completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
        
        # Clean up GPU memory after transcription (gentle cleanup)
        print("  → Cleaning up GPU memory...")
        cleanup_gpu_memory(force_cpu)
        
        return output_path
        
    finally:
        if temp_wav and os.path.exists(temp_wav.name):
            os.unlink(temp_wav.name)


# ============================================================================
# whisper.cpp local transcription (ggml) — works on ALL vendors:
#   NVIDIA (CUDA), AMD (Vulkan/HIP), Intel (Vulkan/SYCL), Apple (Metal), CPU.
# whisper-cli auto-selects the best backend compiled into the binary.
# ============================================================================

WHISPER_CPP_HF_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"


def _find_whisper_cpp_bin():
    """Locate the whisper.cpp CLI: $WHISPER_CPP_BIN, then PATH ('whisper-cli')."""
    import shutil
    env_bin = os.environ.get('WHISPER_CPP_BIN', '').strip()
    if env_bin:
        if Path(env_bin).exists():
            return env_bin
        raise ValueError(f"WHISPER_CPP_BIN points at a missing file: {env_bin}")
    found = shutil.which('whisper-cli')
    if found:
        return found
    raise ValueError(
        "whisper-cli not found. Install it (Arch: sudo pacman -S whisper-cpp) or "
        "build from https://github.com/ggml-org/whisper.cpp with the backend for "
        "your GPU (GGML_CUDA / GGML_VULKAN / GGML_HIP / GGML_SYCL / Metal), then "
        "set WHISPER_CPP_BIN=/path/to/whisper-cli"
    )


def _ensure_whisper_cpp_model():
    """Resolve the ggml model path, downloading it if missing.

    Order: $WHISPER_CPP_MODEL (explicit path) -> models/ggml-<name>.bin in the
    project root (auto-download from ggerganov/whisper.cpp). Default name:
    large-v3; override with WHISPER_CPP_MODEL_NAME (e.g. 'base.en' for a
    quick 148MB model).
    """
    import urllib.request

    explicit = os.environ.get('WHISPER_CPP_MODEL', '').strip()
    if explicit:
        if Path(explicit).exists():
            return explicit
        raise ValueError(f"WHISPER_CPP_MODEL points at a missing file: {explicit}")

    name = os.environ.get('WHISPER_CPP_MODEL_NAME', 'large-v3').strip()
    model_dir = Path(__file__).parent.parent / "models"
    model_path = model_dir / f"ggml-{name}.bin"

    if model_path.exists():
        return str(model_path)

    model_dir.mkdir(parents=True, exist_ok=True)
    url = f"{WHISPER_CPP_HF_BASE}/ggml-{name}.bin"
    print(f"  → Downloading ggml-{name}.bin (~once) from ggerganov/whisper.cpp ...")
    tmp = model_path.with_suffix(".bin.part")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, model_path)
    return str(model_path)


def _run_whisper_cli_asr(audio_path):
    """Run whisper-cli ASR and return segments [{start, end, text}] in seconds.

    The binary auto-selects its best compiled backend (CUDA/Vulkan/HIP/SYCL/
    Metal/CPU). Set WHISPER_CPP_ARGS for extra flags (e.g. '--beam-size 5').
    """
    import shlex
    import subprocess

    binary = _find_whisper_cpp_bin()
    model = _ensure_whisper_cpp_model()

    # whisper-cli ingests 16 kHz mono WAV most reliably; convert like pyannote.
    wav_path, temp_wav = _to_16k_mono_wav(audio_path)
    outbase = None
    try:
        import tempfile
        out_fd = tempfile.NamedTemporaryFile(prefix="whispercpp_", suffix="", delete=False)
        out_fd.close()
        outbase = out_fd.name

        threads = str(min(8, os.cpu_count() or 4))
        cmd = [binary, "-m", model, "-f", wav_path, "-oj", "-of", outbase,
               "-np", "-t", threads]
        if os.environ.get("WHISPER_CPP_LANGUAGE"):
            cmd += ["-l", os.environ["WHISPER_CPP_LANGUAGE"]]
        extra = os.environ.get("WHISPER_CPP_ARGS", "").strip()
        if extra:
            cmd += shlex.split(extra)

        print(f"  → Transcribing with whisper-cli ({binary})...")
        print(f"  → Model: {model}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
            raise RuntimeError("whisper-cli failed:\n" + "\n".join(tail))

        json_path = Path(outbase + ".json")
        import json as _json
        with open(json_path, "r", encoding="utf-8") as f:
            data = _json.load(f)

        segments = []
        # whisper.cpp >= 1.9 writes "transcription"; keep "transcript" as a
        # fallback for older builds.
        items = data.get("transcription") or data.get("transcript") or []
        for item in items:
            text = (item.get("text") or "").strip()
            offsets = item.get("offsets", {})
            start_ms = offsets.get("from", 0)
            end_ms = offsets.get("to", start_ms)
            if text:
                segments.append({
                    "start": start_ms / 1000.0,
                    "end": end_ms / 1000.0,
                    "text": text,
                })

        if not segments:
            raise RuntimeError("whisper-cli produced no transcript segments")

        # Surface the compiled backends from the JSON "systeminfo" field,
        # e.g. "VULKAN = 1" or "CUDA = 1" or CPU feature flags.
        systeminfo = (data.get("systeminfo") or "").strip()
        if systeminfo:
            enabled = [tok.strip() for tok in systeminfo.split("|")
                       if tok.strip() and tok.strip().endswith("= 1")]
            if enabled:
                print(f"  → Backends: {', '.join(enabled[:8])}")

        return segments
    finally:
        if temp_wav and os.path.exists(temp_wav.name):
            os.unlink(temp_wav.name)
        if outbase:
            for suffix in (".json", ".txt", ".srt", ".tsv", ".lrc", ".csv", ".wts", ".vtt"):
                candidate = Path(outbase + suffix)
                if candidate.exists():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass


def transcribe_whisper_cpp(audio_path, output_dir, force_cpu=False, allow_low_mem=False):
    """whisper.cpp local transcription with pyannote speaker diarization.

    Works on every vendor: the ggml binary picks its compiled backend
    (NVIDIA CUDA, AMD Vulkan/HIP, Intel Vulkan/SYCL, Apple Metal, or CPU),
    while diarization uses PyTorch (CUDA/ROCm/MPS/XPU/CPU) as in the
    whisperx path.
    """
    import time

    # Hard gate: refuse on boxes below the local-mode hardware baseline
    check_local_resources(force_cpu=force_cpu, allow_low_mem=allow_low_mem)

    hf_token = os.environ.get('HF_TOKEN')
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable not set (pyannote diarization)")

    if force_cpu and not os.environ.get("WHISPER_CPP_ARGS"):
        os.environ["WHISPER_CPP_ARGS"] = "-ng"  # no-GPU flag for whisper-cli

    start = time.time()
    audio_path_obj = Path(audio_path)

    segments = _run_whisper_cli_asr(str(audio_path_obj))

    # Diarize with pyannote on the best PyTorch device
    device = _pick_accelerator(force_cpu=False)
    print(f"  → Diarizing (pyannote on {device})...")
    diarize_path, temp_wav = _to_16k_mono_wav(str(audio_path_obj))
    try:
        diarize_list = _pyannote_diarize(diarize_path, hf_token, device)
        _assign_speakers_by_overlap(segments, diarize_list)

        speakers = set(seg.get("speaker") for seg in segments)
        print(f"  → Detected {len(speakers)} speakers")

        output_path = save_transcript_files(
            output_dir,
            audio_path_obj.stem,
            "whisper-cpp",
            segments,
        )
        elapsed = time.time() - start
        print(f"  → Completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
        return output_path
    finally:
        if temp_wav and os.path.exists(temp_wav.name):
            os.unlink(temp_wav.name)


def transcribe_whisperx_cloud(audio_path, output_dir):
    """Cloud transcription via Replicate with speaker diarization and word-level timestamps.

    Uses thomasmol/whisper-diarization which provides Whisper Large V3 Turbo with
    word-level and sentence-level timestamps plus speaker diarization via Pyannote.
    """
    import replicate
    import time
    import json
    from pathlib import Path

    api_token = os.environ.get('REPLICATE_API_TOKEN')
    if not api_token:
        raise ValueError("REPLICATE_API_TOKEN environment variable not set")

    audio_path_obj = Path(audio_path)

    print(f"  Uploading and transcribing via Replicate...")
    print(f"  Model: Whisper Large V3 Turbo + Pyannote diarization (thomasmol/whisper-diarization)")

    start_time = time.time()

    try:
        input_params = {
            'file': open(audio_path, 'rb'),
            'language': 'en',
            'group_segments': True,
        }

        prediction = replicate.run(
            "thomasmol/whisper-diarization:1495a9cddc83b2203b0d8d3516e38b80fd1572ebc4bc5700ac1da56a9b3ed886",
            input=input_params,
        )

        elapsed = time.time() - start_time
        print(f"  Transcribed in {elapsed:.1f}s")

        pred_segments = prediction.get('segments', [])
        if not pred_segments:
            raise ValueError("No transcription segments returned from Replicate")

        # Build segment list for transcript output
        segments = []
        for seg in pred_segments:
            start = float(seg.get('start', 0))
            end = float(seg.get('end', 0))
            speaker = seg.get('speaker', 'SPEAKER_00')
            if speaker and not speaker.startswith('SPEAKER_'):
                try:
                    speaker = f'SPEAKER_{int(speaker):02d}'
                except (ValueError, TypeError):
                    speaker = 'SPEAKER_UNKNOWN'
            text = seg.get('text', '').strip()
            segments.append({
                'start': start,
                'end': end,
                'speaker': speaker,
                'text': text,
            })

        speakers = set(seg['speaker'] for seg in segments if seg['speaker'].startswith('SPEAKER_'))
        print(f"  Detected {len(speakers)} speakers")

        # Create output directory (avoid nesting if output_dir already ends with episode name)
        output_dir_path = Path(output_dir)
        if output_dir_path.name == audio_path_obj.stem:
            episode_dir = output_dir_path
        else:
            episode_dir = output_dir_path / audio_path_obj.stem
        episode_dir.mkdir(parents=True, exist_ok=True)

        output_path = save_transcript_files(
            output_dir,
            audio_path_obj.stem,
            "whisperx-cloud",
            segments,
        )

        return output_path

    except Exception as e:
        raise RuntimeError(f"WhisperX Cloud transcription failed: {e}")


def transcribe_assemblyai(audio_path, output_dir):
    """AssemblyAI cloud transcription with speaker diarization"""
    import time
    import assemblyai as aai
    
    api_key = os.environ.get('ASSEMBLYAI_API_KEY')
    if not api_key:
        raise ValueError("ASSEMBLYAI_API_KEY environment variable not set")
    
    aai.settings.api_key = api_key
    audio_file_path = Path(audio_path)
    
    print(f"  Uploading and transcribing...")

    config = aai.TranscriptionConfig(
        # Latest flagship model, with Universal-2 fallback
        speech_model="assemblyai-stt-3-7",
        fallback_speech_model="universal-2",
        language_detection=True,
        speaker_labels=True,
        speakers_expected=None,
        format_text=True,  # Auto-format for readability
        punctuate=True,
        disfluencies=False,
    )

    transcriber = aai.Transcriber()
    # transcribe() blocks until the transcript reaches a terminal status.
    transcript = transcriber.transcribe(str(audio_file_path), config=config)

    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(f"Transcription failed: {transcript.error}")
    
    # Format output - build sentences like WhisperX WITH timestamps
    output_lines = []
    current_speaker = None
    
    if transcript.utterances:
        for utterance in transcript.utterances:
            # Speaker labels are letters ("A", "B", ...); map to SPEAKER_XX.
            try:
                speaker_num = ord(utterance.speaker[0]) - ord('A')
                speaker_label = f"SPEAKER_{speaker_num:02d}"
            except (TypeError, IndexError):
                speaker_label = 'SPEAKER_UNKNOWN'
            start_time = utterance.start / 1000.0  # Convert ms to seconds
            
            if speaker_label != current_speaker:
                if output_lines:
                    output_lines.append('')
                output_lines.append(f'{speaker_label}:')
                current_speaker = speaker_label
            
            # Split text into sentences
            text = utterance.text.strip()
            import re
            sentences = re.split(r'([.!?])\s+', text)
            
            # Rejoin punctuation with sentences and add timestamps
            current_sentence = ''
            for i, part in enumerate(sentences):
                if part in '.!?':
                    current_sentence += part
                    if current_sentence.strip():
                        # Add timestamp to sentence
                        output_lines.append(f'[{start_time:.1f}s] {current_sentence.strip()}')
                    current_sentence = ''
                elif part.strip():
                    current_sentence += part + ' '
            
            # Add any remaining text with timestamp
            if current_sentence.strip():
                output_lines.append(f'[{start_time:.1f}s] {current_sentence.strip()}')
    else:
        output_lines.append('SPEAKER_00:')
        output_lines.append('[0.0s] ' + transcript.text)
    
    # Count speakers
    num_speakers = len(set(utterance.speaker for utterance in transcript.utterances)) if transcript.utterances else 1
    print(f"  Detected {num_speakers} speakers")

    # Create output directory
    output_dir_path = Path(output_dir)
    if output_dir_path.name == audio_file_path.stem:
        episode_dir = output_dir_path
    else:
        episode_dir = output_dir_path / audio_file_path.stem
    episode_dir.mkdir(parents=True, exist_ok=True)

    formatted_text = '\n'.join(output_lines) + '\n'
    return save_raw_transcript_from_text(output_dir, audio_file_path.stem, "assemblyai", formatted_text)


if __name__ == "__main__":
    main()
