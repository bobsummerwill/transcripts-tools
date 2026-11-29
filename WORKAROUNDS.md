# Compatibility Workarounds

Three patches in `install_venv.sh` are still load-bearing. Everything else that
used to live here is now just a version pin, not a workaround.

**Re-check quarterly, or when bumping the pins below.** Verified 2026-11-28
against whisperx `main` (v3.8.6), pyannote `main`, and torchcodec `#995`.

---

## Live patch 1 — WhisperX `use_auth_token`

**Why it is still needed.** `whisperx==3.7.6` defaults `load_model()` to
`vad_method="pyannote"`. That constructs `Pyannote(..., use_auth_token=None)`
(`asr.py:412`) and `load_vad_model()` forwards `use_auth_token` into
`Model.from_pretrained` (`vads/pyannote.py:43`). pyannote 4 dropped the
argument, so an unpatched wheel fails when the model is loaded — every
`whisperx` run, not just diarization.

**Applied by:** `install_venv.sh` step 5 — an in-place rename of
`use_auth_token` to `token` in both `whisperx/asr.py` and
`whisperx/vads/pyannote.py`, then a count check on each file (the install fails
loudly if any call site survives). The rename is position-independent, so a
wheel that moves the call sites still patches correctly.

**Upstream:** [m-bain/whisperX#1407](https://github.com/m-bain/whisperX/pull/1407)
(closed unmerged; `main` still carries both call sites).

**Exit:** a released whisperx wheel with zero `use_auth_token` occurrences.

```bash
python3 -c "import whisperx, pathlib; p = pathlib.Path(whisperx.__file__).parent
print([f for f in ('asr.py','vads/pyannote.py') if 'use_auth_token' in (p/f).read_text()])"
```

Checked against `v3.7.6` and `main`: both patch to zero remaining call sites
and still parse as Python.

## Live patch 2 — `torch.load` `weights_only`

**Why it is still needed.** PyTorch ≥2.6 defaults `torch.load` to
`weights_only=True`; pyannote/Lightning checkpoints reference OmegaConf classes
and fail to unpickle.

**Applied by:** `install_venv.sh` step 8 (Lightning `cloud_io.py`) plus
`_apply_pyannote_torch_compat()` in `scripts/process_single_transcribe_and_diarize.py`
for in-process loads.

**Upstream:** [pyannote/pyannote-audio#1908](https://github.com/pyannote/pyannote-audio/issues/1908)
(closed as an issue, no release fix).

**Exit:** pyannote passes `weights_only` explicitly, or Lightning defaults
local-file loads to `False`.

## Live patch 3 — pyannote / torchcodec ABI

**Why it is still needed.** torchcodec releases are not ABI-compatible with
torch 2.9.1, so pyannote 4's audio loading segfaults or fails to import.

**Applied by:** `install_venv.sh` step 9 — `SoundfileFallbackDecoder` patch in
`pyannote/audio/core/io.py`, then `pip uninstall torchcodec`. Audio decoding
falls back to `soundfile` + ffmpeg.

**Upstream:** [meta-pytorch/torchcodec#995](https://github.com/meta-pytorch/torchcodec/issues/995)
(open; a "warn the user" ticket, not a compatibility fix).

**Exit:** a torchcodec release ABI-compatible with torch 2.9+; then drop the
patch, reinstall torchcodec, and run one local diarization end to end.

---

## Version pins (not workarounds)

| Pin | Reason |
|---|---|
| `whisperx==3.7.6` | Pre-patch line numbers and API shape are known-good |
| `pyannote.audio==4.0.1` | Last 4.x with `torch>=2.8.0` rather than an exact `torch==` pin |
| `speechbrain==1.1.0` | Contains the torchaudio 2.9 fixes upstream merged in [speechbrain#2988](https://github.com/speechbrain/speechbrain/pull/2988) |
| `torch==2.9.1` | CUDA 13 / Blackwell + XPU builds that cover the whole fleet |

None of these need tracking: if a pin is wrong, install or import fails loudly.

---

## Quarterly check

```bash
pip show whisperx pyannote.audio torch torchcodec speechbrain | grep -E "^(Name|Version)"
# then confirm the three exit criteria above still have no released fix
```
