# Transcribe Audio

Transcribe audio files using local WhisperX (GPU) or cloud services (AssemblyAI, Replicate).

## Usage

```
/transcribe <audio_file> [options]
```

## Arguments

- `<audio_file>` - Path to audio file (mp3, wav, m4a, etc.)
- `--transcribers` - Comma-separated list: whisperx, whisper-cpp, assemblyai, whisperx-cloud (default: whisperx)
- `--force` - Reprocess even if output exists
- `--force-cpu` - Force CPU mode for WhisperX (slower)
- `--allow-low-mem` - Proceed below the 32GB RAM local baseline (default: hard-fail)

## Instructions

When the user invokes this command:

1. **Validate the audio file exists** at the specified path

2. **Check environment setup**:
   ```bash
   source setup_env.sh && echo "Environment loaded"
   ```

3. **Run transcription**:
   ```bash
   python3 scripts/process_single_transcribe_and_diarize.py <audio_file> --transcribers <transcribers>
   ```
   Existing outputs are skipped unless `--force` is passed.

4. **Report results**:
   - Output: `intermediates/<episode>/<episode>_<transcriber>.md`

## Examples

```bash
# Local GPU transcription
/transcribe episode001.mp3

# Cloud transcription
/transcribe episode001.mp3 --transcribers assemblyai

# Multiple transcribers
/transcribe episode001.mp3 --transcribers whisperx,assemblyai

# Force reprocess
/transcribe episode001.mp3 --force
```

## Output Structure

```
intermediates/episode001/
  episode001_whisperx.md         # Markdown with timestamps
  episode001_assemblyai.md
```

## Troubleshooting

- **OOM errors**: Script auto-retries with smaller batch sizes (32 -> 4 -> 1)
- **CPU mode**: Use `--force-cpu` if GPU unavailable
- **Local mode is gated**: 32GB physical RAM minimum, 8GB VRAM baseline. The run refuses below that instead of degrading — override with `--allow-low-mem`.
- **Diarization needs HF_TOKEN**: Ensure `setup_env.sh` is sourced
