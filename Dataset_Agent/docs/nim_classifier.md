# NVIDIA NIM image relevance filtering

`run_classifier.py` uses `NIMImageClassifier` from `src/tools/nim_validator.py`.
The default model is `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`.
The existing SigLIP pipeline is independent. The old Gemini module and experimental
benchmarks remain available for reference; the classifier CLI no longer calls Gemini.

## Configuration

Set `NVIDIA_API_KEY` in `Dataset_Agent/.env`. The CLI loads this file relative
to its own location. Existing process environment variables take precedence.
Optional defaults:

```dotenv
NVIDIA_CLASSIFY_MODEL=nvidia/nemotron-3-nano-omni-30b-a3b-reasoning
NVIDIA_INVOKE_URL=https://integrate.api.nvidia.com/v1/chat/completions
NVIDIA_MAX_TOKENS=65536
NVIDIA_REASONING_BUDGET=16384
NVIDIA_TIMEOUT=300
```

Requests use non-streaming OpenAI-compatible image messages (JPEG data URLs),
temperature 0.6 and top_p 0.95. Thinking uses the model default and the supplied
reasoning_budget. The parser ignores separate reasoning_content and strips
inline `<think>...</think>` before parsing the final JSON.

## Run from Dataset_Agent

```powershell
conda activate learning_env
python run_classifier.py -c "black soldier larvae" --dry-run
python run_classifier.py -c "black soldier larvae" --grid-size 2 --rpm 5
```

Dry-run still sends images to NVIDIA and calls the API, but writes no output images.
Grid size 1 processes single images; 2, 3 and 4 group 4, 9 and 16 images per request.
The existing lenient relevance prompts are retained.

Successful decisions copy images to `data/validated/nim__<class>/` or
`data/rejected/nim__<class>/`. Original images are never removed. API failures,
truncated output, malformed JSON and non-boolean decisions count as errors;
those images are not copied to either output. Authentication errors stop the run.
429 and server/transport errors are retried up to three total attempts, respecting
Retry-After and the configured request rate. Output copies already present are
left unchanged. The CLI reprocesses source images on rerun.

## Offline checks

```powershell
conda activate learning_env
python -B -m unittest tests.test_nim_validator -v
```

These tests mock the API and do not require credentials. Live endpoint behavior
and relevance accuracy require a real key and a labeled evaluation sample.
