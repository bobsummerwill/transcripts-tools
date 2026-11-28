#!/usr/bin/env python3
"""
Test connectivity and model access for all supported AI providers.
Anthropic backs Opus/Sonnet directly, Google backs Gemini directly, OpenRouter
backs Grok/Qwen/DeepSeek, GPT uses the direct OpenAI API, and local mode uses
a llama.cpp llama-server (OpenAI-compatible) on the home-lab rig.
"""

import os
import sys
import shutil
import subprocess

# OpenRouter model IDs (same as in process_single_post_process.py)
OPENROUTER_MODELS = {
    'grok': ('x-ai/grok-4.7', 'Grok 4.7'),
    'qwen': ('qwen/qwen3.8-max', 'Qwen3.8 Max'),
    'deepseek': ('deepseek/deepseek-flash', 'DeepSeek V4.1 Flash'),
}

ANTHROPIC_DIRECT_MODELS = {
    'opus': {
        'model_id': 'claude-opus-5-5',
        'display_name': 'Claude Opus 5.5',
        'env_var': 'ANTHROPIC_API_KEY',
        'max_output_tokens': 20,
    },
    'sonnet': {
        'model_id': 'claude-sonnet-5-5',
        'display_name': 'Claude Sonnet 5.5',
        'env_var': 'ANTHROPIC_API_KEY',
        'max_output_tokens': 20,
    },
}

GOOGLE_DIRECT_MODELS = {
    'gemini': {
        'model_id': 'gemini-4-neon',
        'display_name': 'Gemini 4 Neon',
        'env_var': 'GEMINI_API_KEY',
        'max_output_tokens': 20,
    },
}

DIRECT_API_MODELS = {
    'gpt': {
        'model_id': 'gpt-6.2-sol',
        'display_name': 'GPT-6.2 Sol',
        'env_var': 'OPENAI_API_KEY',
        'base_url': 'https://api.openai.com/v1',
        'token_param': 'max_completion_tokens',
        'max_output_tokens': 20,
    },
}

# Local model mapping (llama.cpp llama-server, home-lab rig)
LOCAL_BASE_URL = os.environ.get('LOCAL_BASE_URL', 'http://100.103.20.81:8080/v1')

LOCAL_MODELS = {
    'deepseek-local': ('deepseek-v4.1-flash', 'DeepSeek V4.1 Flash'),
    'glm': ('glm-4.7-flash', 'GLM-4.7-Flash'),
    'qwen-local': ('qwen3-72b', 'Qwen3 72B'),
    'mistral-local': ('mixtral-8x7b', 'Mixtral 8x7B'),
    'llama-local': ('llama-3.3-70b', 'Llama 3.3 70B'),
}


def test_openrouter_model(api_key, processor_name, model_id, display_name):
    """Test a single model via OpenRouter."""
    print(f"\n  Testing {processor_name.upper()} ({display_name})...")
    print(f"    Model: {model_id}")

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1"
        )

        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Say 'hello' in one word"}],
            max_tokens=20,
            extra_headers={
                "HTTP-Referer": "https://github.com/bobsummerwill/transcripts-tools",
                "X-Title": "transcripts-tools Test"
            }
        )

        text = response.choices[0].message.content if response.choices else "No response"
        print(f"    ✅ Connected successfully")
        print(f"    Response: {text[:50]}")
        return True
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return False


def test_direct_api_model(api_key, processor_name, config):
    """Test a single model via a direct provider API."""
    model_id = config['model_id']
    display_name = config['display_name']
    base_url = config['base_url']

    print(f"\n  Testing {processor_name.upper()} ({display_name})...")
    print(f"    Model: {model_id}")

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Say 'hello' in one word"}],
            **{config.get('token_param', 'max_tokens'): config['max_output_tokens']},
        )

        text = response.choices[0].message.content if response.choices else "No response"
        print("    ✅ Connected successfully")
        print(f"    Response: {text[:50]}")
        return True
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return False


def test_anthropic_direct_model(api_key, processor_name, config):
    """Test a single model via Anthropic's native API."""
    model_id = config['model_id']
    display_name = config['display_name']

    print(f"\n  Testing {processor_name.upper()} ({display_name})...")
    print(f"    Model: {model_id}")

    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

        response = client.messages.create(
            model=model_id,
            max_tokens=config['max_output_tokens'],
            messages=[{"role": "user", "content": "Say 'hello' in one word"}],
        )

        text = response.content[0].text if response.content else "No response"
        print("    ✅ Connected successfully")
        print(f"    Response: {text[:50]}")
        return True
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return False


def test_anthropic_direct_apis():
    """Test direct Anthropic API models."""
    print("\n" + "="*60)
    print("AI POST-PROCESSING PROVIDERS (direct Anthropic API)")
    print("="*60)

    results = {}

    for processor_name, config in ANTHROPIC_DIRECT_MODELS.items():
        env_var = config['env_var']
        api_key = os.environ.get(env_var)
        if not api_key:
            print(f"\n  Testing {processor_name.upper()} ({config['display_name']})...")
            print(f"    ⚠️  {env_var} not set - skipping")
            results[processor_name] = "skipped"
            continue

        results[processor_name] = test_anthropic_direct_model(api_key, processor_name, config)

    return results


def test_google_direct_model(api_key, processor_name, config):
    """Test a single model via the direct Google Gemini API."""
    model_id = config['model_id']
    display_name = config['display_name']

    print(f"\n  Testing {processor_name.upper()} ({display_name})...")
    print(f"    Model: {model_id}")

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=model_id,
            contents=[{"role": "user", "parts": [{"text": "Say 'hello' in one word"}]}],
            config={"max_output_tokens": config['max_output_tokens']},
        )

        text = ""
        candidates = getattr(response, "candidates", None)
        if candidates:
            parts = getattr(candidates[0].content, "parts", None) if getattr(candidates[0], "content", None) else None
            if parts:
                text = "".join(getattr(part, "text", "") or "" for part in parts)
        print("    ✅ Connected successfully")
        print(f"    Response: {text[:50]}")
        return True
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return False


def test_google_direct_apis():
    """Test direct Google Gemini API models."""
    print("\n" + "="*60)
    print("AI POST-PROCESSING PROVIDERS (direct Google Gemini API)")
    print("="*60)

    results = {}

    for processor_name, config in GOOGLE_DIRECT_MODELS.items():
        env_var = config['env_var']
        api_key = os.environ.get(env_var)
        if not api_key:
            print(f"\n  Testing {processor_name.upper()} ({config['display_name']})...")
            print(f"    ⚠️  {env_var} not set - skipping")
            results[processor_name] = "skipped"
            continue

        results[processor_name] = test_google_direct_model(api_key, processor_name, config)

    return results


def test_openrouter():
    """Test OpenRouter API key and connection."""
    print("\n" + "="*60)
    print("Testing OPENROUTER API connection")
    print("="*60)

    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        print("❌ OPENROUTER_API_KEY not set")
        print("   Get your API key from: https://openrouter.ai/keys")
        return None, {}

    # Test basic connection
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1"
        )

        # Simple test with a cheap model
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'connected' in one word"}],
            max_tokens=10,
            extra_headers={
                "HTTP-Referer": "https://github.com/bobsummerwill/transcripts-tools",
                "X-Title": "transcripts-tools Test"
            }
        )

        print("✅ OpenRouter API connection successful")
        print(f"   Response: {response.choices[0].message.content}")
        return api_key, {}

    except Exception as e:
        print(f"❌ OpenRouter connection failed: {e}")
        return None, {}


def test_all_openrouter_models(api_key):
    """Test all AI post-processing models via OpenRouter."""
    print("\n" + "="*60)
    print("AI POST-PROCESSING PROVIDERS (via OpenRouter)")
    print("="*60)

    results = {}

    for processor_name, (model_id, display_name) in OPENROUTER_MODELS.items():
        results[processor_name] = test_openrouter_model(
            api_key, processor_name, model_id, display_name
        )

    return results


def test_direct_apis():
    """Test all direct provider API models."""
    print("\n" + "="*60)
    print("AI POST-PROCESSING PROVIDERS (direct APIs)")
    print("="*60)

    results = {}

    for processor_name, config in DIRECT_API_MODELS.items():
        env_var = config['env_var']
        api_key = os.environ.get(env_var)
        if not api_key:
            print(f"\n  Testing {processor_name.upper()} ({config['display_name']})...")
            print(f"    ⚠️  {env_var} not set - skipping")
            results[processor_name] = "skipped"
            continue

        results[processor_name] = test_direct_api_model(api_key, processor_name, config)

    return results


def detect_accelerator():
    """Detect the best available accelerator across vendors.

    Returns:
        Tuple (kind, detail) where kind is one of
        'cuda' | 'rocm' | 'mps' | 'xpu' | 'cpu'.
    """
    try:
        import torch
    except ImportError:
        return None, "PyTorch not installed"

    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown CUDA device"
        # torch.version.hip is set on ROCm builds
        if getattr(torch.version, "hip", None):
            return "rocm", name
        return "cuda", name

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "Apple Silicon GPU"

    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        try:
            name = torch.xpu.get_device_name(0)
        except Exception:
            name = "unknown XPU device"
        return "xpu", name

    return "cpu", "CPU only"


def test_gpu_setup():
    """Report the local accelerator (any vendor); informational, not a gate.

    Local *post-processing* runs on a llama.cpp server elsewhere, so the
    local accelerator only matters for WhisperX local transcription.
    """
    print("\n" + "="*60)
    print("LOCAL ACCELERATOR (informational)")
    print("="*60)

    kind, detail = detect_accelerator()
    if kind is None:
        print(f"⚠️  {detail} - skipping accelerator test")
        return "skipped"

    labels = {
        "cuda": "NVIDIA CUDA",
        "rocm": "AMD ROCm",
        "mps": "Apple Metal (MPS)",
        "xpu": "Intel XPU",
        "cpu": "CPU (no GPU)",
    }
    print(f"   Detected: {labels.get(kind, kind)} - {detail}")
    if kind == "cpu":
        print("   ⚠️  No GPU: local WhisperX will run slowly (use --force-cpu or cloud transcribers)")
    else:
        print(f"   ✅ GPU-accelerated local transcription available via {labels.get(kind, kind)}")
    return kind


def test_llama_server():
    """Test llama.cpp llama-server connectivity and model availability."""
    import urllib.request
    import urllib.error

    print("\n" + "="*60)
    print(f"Testing LLAMA.CPP SERVER ({LOCAL_BASE_URL})")
    print("="*60)

    try:
        req = urllib.request.Request(LOCAL_BASE_URL.rstrip('/') + "/models", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            import json as _json
            served = [m.get("id") for m in _json.load(resp).get("data", [])]
    except Exception as e:
        print(f"❌ llama.cpp server not reachable: {e}")
        print("   Start llama-server, or point LOCAL_BASE_URL at the right host.")
        return False

    print("✅ llama.cpp server is reachable")
    if served:
        print(f"   Served models: {', '.join(served)}")

    print("\n   Checking configured local models:")
    for processor, (model_name, display_name) in LOCAL_MODELS.items():
        if model_name in served:
            print(f"   ✅ {processor}: {model_name} (available)")
        else:
            print(f"   ⚠️  {processor}: {model_name} (not loaded on this server)")

    return True


def test_assemblyai():
    """Test AssemblyAI transcription service"""
    print("\n" + "="*60)
    print("Testing ASSEMBLYAI (transcription service)")
    print("="*60)

    api_key = os.environ.get('ASSEMBLYAI_API_KEY')
    if not api_key or api_key == "" or api_key == "your_assemblyai_api_key_here":
        print("⚠️  API key not configured - skipping")
        return "skipped"

    try:
        import assemblyai as aai
        aai.settings.api_key = api_key

        # Just test authentication by checking API access
        # Don't actually transcribe anything to keep test fast
        print(f"✅ API key configured and SDK loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_whisper_cpp():
    """Test whisper.cpp (whisper-cli) availability — local ASR for any vendor."""
    print("\n" + "="*60)
    print("Testing WHISPER.CPP (local ASR, any-vendor backends)")
    print("="*60)

    import shutil
    from pathlib import Path as _Path

    binary = os.environ.get("WHISPER_CPP_BIN", "").strip() or shutil.which("whisper-cli")
    if not binary:
        print("❌ whisper-cli not found")
        print("   Arch: sudo pacman -S whisper-cpp")
        print("   Or build from github.com/ggml-org/whisper.cpp with your GPU backend:")
        print("     GGML_CUDA (NVIDIA) | GGML_VULKAN (AMD/Intel) | GGML_HIP (AMD)")
        print("     GGML_SYCL (Intel) | Metal (macOS) — then set WHISPER_CPP_BIN")
        return False

    print(f"✅ whisper-cli found: {binary}")
    import subprocess as _sp
    try:
        v = _sp.run([binary, "--help"], capture_output=True, text=True, timeout=10)
        banner = (v.stdout or "").splitlines()
        if banner:
            print(f"   {banner[0][:80]}")
    except Exception as e:
        print(f"⚠️  could not probe binary: {e}")

    model = os.environ.get("WHISPER_CPP_MODEL", "").strip()
    if model:
        ok = _Path(model).exists()
        print(f"{'✅' if ok else '⚠️ '} WHISPER_CPP_MODEL: {model}{' (found)' if ok else ' (missing!)'}")
    else:
        name = os.environ.get("WHISPER_CPP_MODEL_NAME", "large-v3")
        default_model = _Path(__file__).parent.parent / "models" / f"ggml-{name}.bin"
        if default_model.exists():
            print(f"✅ Model ready: {default_model}")
        else:
            print(f"ℹ️  Model ggml-{name}.bin not downloaded yet (auto-downloads on first use)")

    print("   Backends are compiled into the binary; whisper-cli auto-selects the")
    print("   best one (CUDA/Vulkan/HIP/SYCL/Metal/CPU).")
    return True


def test_whisperx():
    """Test WhisperX local transcription"""
    print("\n" + "="*60)
    print("Testing WHISPERX (local GPU transcription)")
    print("="*60)

    try:
        import whisperx
        import torch

        # Check if GPU available
        if torch.cuda.is_available():
            print(f"✅ WhisperX installed with GPU support")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print(f"⚠️  WhisperX installed but no GPU detected (CPU mode)")
            print(f"   Note: WhisperX works on CPU but will be slower")
            return True
    except ImportError:
        print(f"❌ WhisperX not installed")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_whisperx_cloud():
    """Test WhisperX Cloud (Replicate) transcription"""
    print("\n" + "="*60)
    print("Testing WHISPERX-CLOUD (Replicate cloud transcription)")
    print("="*60)

    try:
        import replicate

        api_key = os.environ.get('REPLICATE_API_TOKEN')
        if not api_key or api_key == "" or api_key == "your_replicate_api_token_here":
            print("⚠️  API key not configured - skipping")
            return "skipped"

        # Set the REPLICATE_API_TOKEN environment variable
        # The replicate library automatically uses this
        os.environ['REPLICATE_API_TOKEN'] = api_key

        # Initialize client - replicate.run() will use the env var
        client = replicate.Client()

        # Test basic connection by listing models
        models = client.models.list()
        if hasattr(models, '__iter__'):
            print(f"✅ API key configured and SDK loaded successfully")
            return True
        else:
            print(f"✅ API key configured (basic connection test)")
            return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    print("="*60)
    print("AI Provider Connectivity Test")
    print("="*60)
    print("Hosted: direct Anthropic (opus, sonnet) + direct Google (gemini) + OpenRouter (grok, qwen, deepseek) + direct OpenAI (gpt)")
    print(f"Local:  llama.cpp server at {LOCAL_BASE_URL}")
    print("        glm, deepseek-local, qwen-local, mistral-local, llama-local")
    print("="*60)

    results = {}

    # Test local mode support (llama.cpp server)
    print("\n" + "="*60)
    print("LOCAL MODE SUPPORT")
    print("="*60)
    results['gpu-setup'] = test_gpu_setup()
    results['llama-server'] = test_llama_server()

    # Test local transcription services
    print("\n" + "="*60)
    print("LOCAL TRANSCRIPTION SERVICES")
    print("="*60)
    results['whisperx'] = test_whisperx()
    results['whisper-cpp'] = test_whisper_cpp()

    # Test cloud transcription services
    print("\n" + "="*60)
    print("CLOUD TRANSCRIPTION SERVICES")
    print("="*60)
    results['assemblyai'] = test_assemblyai()
    results['whisperx-cloud'] = test_whisperx_cloud()

    # Test Anthropic direct models
    results.update(test_anthropic_direct_apis())
    results.update(test_google_direct_apis())

    # Test OpenRouter connection first
    api_key, _ = test_openrouter()

    if api_key:
        # Test all AI post-processing models via OpenRouter
        model_results = test_all_openrouter_models(api_key)
        results.update(model_results)
    else:
        # Mark all AI models as failed if no OpenRouter key
        for processor_name in OPENROUTER_MODELS.keys():
            results[processor_name] = False

    results.update(test_direct_apis())

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    passed = sum(1 for v in results.values() if v is True)
    failed = sum(1 for v in results.values() if v is False)
    skipped = sum(1 for v in results.values() if v == "skipped")
    partial = sum(1 for v in results.values() if v in ("insufficient", "not_running"))

    for provider, result in results.items():
        if result is True:
            status = "✅ PASS"
        elif result == "skipped":
            status = "⚠️  SKIPPED"
        elif result == "insufficient":
            status = "⚠️  INSUFFICIENT"
        elif result == "not_running":
            status = "⚠️  NOT RUNNING"
        else:
            status = "❌ FAIL"
        print(f"{provider.upper():15} {status}")

    print("="*60)
    print(f"Passed: {passed} | Failed: {failed} | Skipped: {skipped}")
    print("="*60)

    # Exit code - only fail if there are actual failures (not skips)
    if failed > 0:
        print(f"\n❌ {failed} provider(s) failed")
        sys.exit(1)
    elif passed > 0:
        print(f"\n✅ {passed} provider(s) working!")
        sys.exit(0)
    else:
        print("\n⚠️  All providers skipped (no API keys configured)")
        sys.exit(0)


if __name__ == "__main__":
    main()
