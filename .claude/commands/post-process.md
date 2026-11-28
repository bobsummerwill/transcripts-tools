# Post-Process Transcript

Run AI post-processing on transcripts to fix technical terms, names, and formatting.

## Usage

```
/post-process <transcript_file> [options]
```

## Arguments

- `<transcript_file>` - Path to transcript file (.md or .txt from intermediates/)
- `--processors` - Comma-separated list of AI processors (default: opus)
- `--mode` - `hosted` (direct provider APIs + OpenRouter) or `local` (llama.cpp server) (default: hosted)
- `--save-hallucinated` - Keep output even when the hallucination guard fires (default: reject punctuation walls / phrase loops and report)

## Available Processors

### Hosted
| Processor | Model | Context | Best For |
|-----------|-------|---------|----------|
| opus | Claude Opus 5.5 | 1M | Premium quality |
| sonnet | Claude Sonnet 5.5 | 1M | Fast, high quality, cheaper |
| gemini | Gemini 4 Neon | 1M | Long documents, technical |
| grok | Grok 4.7 | 500K | High benchmark performance |
| qwen | Qwen3.8 Max | 1M | Multilingual, open weights |
| deepseek | DeepSeek V4.1 Flash | 1M | Ultra-cheap bulk runs |
| gpt | GPT-6.2 Sol | 1M+ | OpenAI-native |

### Local (llama.cpp llama-server via `LOCAL_BASE_URL`)
| Processor | Model |
|-----------|-------|
| deepseek-local | DeepSeek V4.1 Flash |
| glm | GLM-4.7-Flash |
| qwen-local | Qwen3 72B |
| mistral-local | Mixtral 8x7B |
| llama-local | Llama 3.3 70B |

## Instructions

When the user invokes this command:

1. **Validate the transcript file exists**

2. **Check environment**:
   ```bash
   source setup_env.sh && echo "ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY:+SET} GEMINI_API_KEY: ${GEMINI_API_KEY:+SET} OPENROUTER_API_KEY: ${OPENROUTER_API_KEY:+SET}"
   ```

3. **Run post-processing**:
   ```bash
   python3 scripts/process_single_post_process.py <transcript_file> --processors <processors> [--mode <mode>]
   ```

4. **Report results**:
   - Output location: `outputs/<episode-name>/<episode-name>_<transcriber>_<processor>.md`
   - Processing time

## Examples

```bash
# Single high-quality processor
/post-process intermediates/episode001/episode001_assemblyai.md --processors opus

# All hosted processors
/post-process intermediates/episode001/episode001_assemblyai.md --processors opus,sonnet,gemini,grok,qwen,deepseek,gpt

# Local mode (home-lab llama.cpp server)
/post-process intermediates/episode001/episode001_assemblyai.md --processors deepseek-local --mode local
```

## Output Structure

```
outputs/
  episode001/
    episode001_assemblyai_opus.md
    episode001_assemblyai_gemini.md
    ...
```
