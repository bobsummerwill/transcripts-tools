# AI Providers for Transcript Post-Processing

Hosted post-processing uses direct Anthropic access for Opus/Sonnet, the **direct Google Gemini API** for Gemini, **OpenRouter** for Grok/Qwen/DeepSeek, and direct OpenAI access for GPT-6.2 Sol.
Get your OpenRouter key from: https://openrouter.ai/keys, your Anthropic key from the Anthropic Console, and your Gemini key from https://aistudio.google.com/apikey.

**Local Mode**: 5 models run locally via ollama on dual RTX 3090s (48GB).

## Hosted Models

| Processor | Model | Route | Model ID | Context | Weights |
|-----------|-------|-------|----------|---------|---------|
| **opus** | Claude Opus 5.5 | Direct Anthropic API | `claude-opus-5-5` | 1M | Closed |
| **sonnet** | Claude Sonnet 5.5 | Direct Anthropic API | `claude-sonnet-5-5` | 1M | Closed |
| **gemini** | Gemini 4 Neon | Direct Google Gemini API | `gemini-4-neon` | 1M | Closed |
| **grok** | Grok 4.7 | OpenRouter | `x-ai/grok-4.7` | 500K | Closed |
| **qwen** | Qwen3.8 Max | OpenRouter | `qwen/qwen3.8-max` | 1M | Open |
| **deepseek** | DeepSeek V4.1 Flash | OpenRouter | `deepseek/deepseek-flash` | 1M | Open |
| **gpt** | GPT-6.2 Sol | Direct OpenAI API | `gpt-6.2-sol` | 1M+ | Closed |

## Local Models (ollama, fit on 48GB)

| Processor | Model | ollama ID | VRAM | Notes |
|-----------|-------|-----------|------|-------|
| **glm** | GLM-4.7-Flash | `glm-4.7-flash:q4_K_M` | ~19GB | Same as hosted, just local |
| **deepseek-local** | DeepSeek-R1 70B | `deepseek-r1:70b` | ~40GB | Distilled (not V3.2) |
| **qwen-local** | Qwen3 72B | `qwen3:72b` | ~45GB | Dense (not Max) |
| **mistral-local** | Mixtral 8x7B | `mixtral:8x7b` | ~27GB | MoE 47B (not Large) |
| **llama-local** | Llama 3.3 70B | `llama3.3:70b` | ~40GB | Llama 3.3 (not Llama 4) |

## Setup

### 1. Get Hosted API Keys
Sign up at https://openrouter.ai and create an API key for `grok`, `qwen`, and `deepseek`.
Get an Anthropic API key for `opus`/`sonnet`.
Get a Gemini API key (https://aistudio.google.com/apikey) for `gemini`.
Get an OpenAI API key for `gpt`.

### 2. Configure Environment
```bash
# Edit setup_env.sh and add your key
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
export ANTHROPIC_API_KEY="sk-ant-your-anthropic-key-here"
export OPENAI_API_KEY="sk-your-openai-key-here"

# Source the environment
source setup_env.sh
```

### 3. Test Connection
```bash
python3 scripts/test_ai_providers.py
```

## Usage

### Process Transcripts (Hosted Mode - Default)
```bash
# Single processor
python3 scripts/process_single_post_process.py transcript.md --processors opus

# GPT-6.2 Sol via direct OpenAI API
python3 scripts/process_single_post_process.py transcript.md --processors gpt

# All hosted processors
python3 scripts/process_single_post_process.py transcript.md --processors opus,sonnet,gemini,grok,qwen,deepseek,gpt

# Explicit hosted mode
python3 scripts/process_single_post_process.py transcript.md --processors grok,gpt --mode hosted
```

### Process Transcripts (Local Mode)
```bash
# Run GLM locally via ollama (requires 2x RTX 3090)
python3 scripts/process_single_post_process.py transcript.md --processors glm --mode local

# Run large local models (70B+)
python3 scripts/process_single_post_process.py transcript.md --processors deepseek-local --mode local
python3 scripts/process_single_post_process.py transcript.md --processors qwen-local --mode local
python3 scripts/process_single_post_process.py transcript.md --processors llama-local --mode local
python3 scripts/process_single_post_process.py transcript.md --processors mistral-local --mode local

# Multiple local models (run sequentially)
python3 scripts/process_single_post_process.py transcript.md --processors glm,deepseek-local,llama-local --mode local
```

**Note**: Local mode requires:
- 2x NVIDIA RTX 3090 GPUs (48GB total VRAM)
- ollama installed and running (`ollama serve`)
- Models pulled (see Local Model Setup below)

## Model Details

### Claude Opus (`opus`)
- **Context**: 200K tokens, 32K output by default
- **Best For**: Premium quality, nuanced understanding
- **Notes**: Uses `ANTHROPIC_API_KEY` only; no OpenRouter fallback

### Claude Opus 5.5 (`opus`)
- **Context**: 1M tokens, 128K output
- **Best For**: Premium quality, nuanced understanding
- **Notes**: Uses `ANTHROPIC_API_KEY` only; no OpenRouter fallback

### Claude Sonnet 5.5 (`sonnet`)
- **Context**: 1M tokens, 128K output
- **Best For**: Fast, high-quality cleanup at half the Opus price
- **Notes**: Uses `ANTHROPIC_API_KEY` only; no OpenRouter fallback

### Gemini 4 Neon (`gemini`)
- **Context**: 1M tokens, large output
- **Best For**: Very long documents, technical content
- **Notes**: Direct Google Gemini API via `GEMINI_API_KEY` (google-genai SDK); override with `GEMINI_MODEL` (e.g. `gemini-4-hydrogen`)

### Grok 4.7 (`grok`)
- **Context**: 500K tokens
- **Best For**: Complex reasoning, high benchmark performance
- **Notes**: Uses internal reasoning that consumes output tokens

### Qwen3.8 Max (`qwen`)
- **Context**: 1M tokens
- **Best For**: Multilingual content, agentic tasks
- **Notes**: Open weights

### DeepSeek V4.1 Flash (`deepseek`)
- **Context**: 1M tokens
- **Best For**: Ultra-cheap bulk post-processing
- **Notes**: Peak $0.30/$1.20 per 1M tokens; off-peak half price

### GPT-6.2 Sol (`gpt`)
- **Context**: 1M+ tokens, 128K output
- **Best For**: OpenAI-native transcript cleanup
- **Notes**: Uses direct OpenAI API via `OPENAI_API_KEY`; override with `OPENAI_MODEL` (e.g. `gpt-6.2-astra`)

## Recommendations

### For Typical Transcripts (60-90 min)
- **Word count**: ~10,000-15,000 words
- **Token count**: ~20,000-40,000 tokens
- **Total with prompts**: ~45,000 tokens

All 5 hosted models have sufficient context for typical transcripts.

### Best Quality
1. **Claude Opus 5.5** - Successor to the Opus that was consistently Tier 1
2. **Claude Sonnet 5.5** - Near-Opus quality at half the price
3. **Gemini 4 Neon** - Reliable, good for long content
4. **GPT-6.2 Sol** - OpenAI-native option with very large context
5. **Grok 4.7** - Strong benchmark performance
6. **Qwen3.8 Max** - Open weights, multilingual
7. **DeepSeek V4.1 Flash** - Cheapest respectable quality

## OpenRouter Benefits

- **Single API key** for 3 cross-provider models
- **Unified billing** across providers
- **Automatic failover** if a provider is down
- **Pay-as-you-go** with no monthly minimums

## Local Mode (--mode local)

Run models locally via ollama instead of OpenRouter API.

### Hardware Requirements
- **Required**: 2x NVIDIA RTX 3090 (48GB total VRAM)
- **Hard fail**: Script exits if hardware not detected

### Local Model Setup
```bash
# Install ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Start ollama server
ollama serve

# Pull the models you want to use
ollama pull glm-4.7-flash:q4_K_M     # GLM-4.7-Flash (~19GB)
ollama pull deepseek-r1:70b           # DeepSeek-R1 70B (~40GB)
ollama pull qwen3:72b                 # Qwen3 72B (~45GB)
ollama pull mixtral:8x7b              # Mixtral 8x7B (~27GB)
ollama pull llama3.3:70b              # Llama 3.3 70B (~40GB)

# Test local mode
python3 scripts/process_single_post_process.py transcript.md --processors glm --mode local
python3 scripts/process_single_post_process.py transcript.md --processors deepseek-local --mode local
```

*Document last updated: November 2026*
