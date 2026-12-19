# Qwen3.8 27B Q8 local gateway

One Python process on 127.0.0.1:4000 routes to one preferred Modal workspace at a time. [llama.cpp at the pinned revision](https://github.com/ggml-org/llama.cpp/blob/58f0de9492395485068b76f02e19637bae171666/tools/server/README.md) handles the Anthropic Messages and OpenAI Chat Completions formats directly, including SSE and tools. The router maps every requested model to qwen38-27b-q8. The original messages, tool definitions, tool results and output budget go through unchanged. Support for provider-specific fields depends on the server and embedded Jinja template. Text only. No vision projector, speculative decoding, Responses API or guaranteed support for Claude-specific beta features.

## Setup on Windows

Use Python 3.12 and your Modal profiles (copy `config.example.json` to `config.json` and replace `workspace-1`..`workspace-4` with your `~/.modal.toml` profile names) with access to `main`, proxy token creation, and a `huggingface-secret` containing `HF_TOKEN`. Run in PowerShell from this folder.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python deploy.py
python router.py
~~~

Deployment incurs CPU build, storage and download costs. Each profile gets its own qwen38-27b-q8 app and qwen38-q8-c5d70cf0 Volume. The script uses isolated subprocesses, creates [Modal proxy tokens](https://modal.com/docs/guide/webhook-proxy-auth) and writes them and a random local API key to ignored local.json. Restrict this file to your Windows account. Proxy tokens can access other protected endpoints in their workspace. For RBAC workspaces set $env:QWEN_MODAL_RBAC='1' before deployment to grant main access. Keep local.json between runs. Re-running reuses saved tokens, redeploys the same names, and skips a correctly sized GGUF. If a token is revoked, remove its backend entry from local.json and rerun. Resolve errors on failed profiles before starting the router.

The deployed CPU function fetches the 30,239,020,576-byte Q8_0 file from [the pinned repository](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/tree/c5d70cf08a2b0e4671e17cf2cc0ce3d822eae83a). Only inference traffic wakes the GPU. Do not send requests during setup.

In another PowerShell session start Claude Code from this folder (or pass `<path-to-repo>\run_claude.ps1` from any project directory) using

~~~powershell
& .\run_claude.ps1
~~~

For OpenAI clients and manual checks, dot-source the launcher in a dedicated shell. This replaces API environment variables in that shell. The agent should use OPENAI_BASE_URL and OPENAI_API_KEY with model qwen38-27b-q8. Allow a long client timeout for cold starts.

~~~powershell
. .\run_claude.ps1
$h = @{Authorization="Bearer $env:OPENAI_API_KEY"}
Invoke-RestMethod "$env:ANTHROPIC_BASE_URL/health" -Headers $h | ConvertTo-Json -Depth 5
$body = @{model='qwen38-27b-q8'; messages=@(@{role='user';content='Say hello'});max_tokens=256} | ConvertTo-Json -Depth 5
# The next two calls start billable GPU inference
Invoke-RestMethod "$env:OPENAI_BASE_URL/chat/completions" -Headers $h -Method Post -ContentType application/json -Body $body
Invoke-RestMethod "$env:OPENAI_BASE_URL/messages" -Headers $h -Method Post -ContentType application/json -Body $body
~~~

Both Bearer and x-api-key work locally. GET /v1/models and GET /health never wake GPUs. POST /v1/messages/count_tokens runs on the model server. POST /reset with the same headers clears in-memory circuit state and returns preference to the first profile. The next inference probes again. Restarting also clears state.

## Capacity and cost

The GGUF header gives 65 blocks including one next-token prediction layer, full attention every fourth block, 4 KV heads of dimension 256, and trained context 262144. Assuming 16 full-attention layers, Q8_0 K and V consume approximately 16 × 4 × 256 × 2 × 34/32 × 262144 = 8.5 GiB per slot. Four slots use ~34 GiB plus 28.16 GiB for weights. RTX PRO 6000 (96 GB, SM120) should leave space for recurrent state, checkpoints, CUDA and scratch buffers. This is an estimate. Confirm memory and n_ctx_per_seq=262144 in startup logs. If needed halve both --parallel and --ctx-size to keep 262144 per slot. Inputs, tools and generated tokens share that limit. No router output clamp.

Each workspace allows one GPU, zero minimum and 180 seconds idle before scale-down. Five concurrent HTTP inputs allow four generation slots plus a queue or health request. Continuous batching, Flash Attention, split KV slots and prompt caching are enabled. Stable prefixes and sticky routing improve reuse. Hybrid recurrent state can restrict partial reuse. Cache is ephemeral and never shared across workspaces. At the supplied GPU rate idle tail alone can cost ~$0.17 plus CPU and RAM.

## Failover

Copy config.example.json to config.json to reorder profiles, adjust the port or change thresholds. Run one router process. At startup and every 900 seconds a background task sums completed UTC days and hours for the entire workspace using the Modal SDK. The default $30 usage threshold excludes a workspace through the month. Set monthly_usage_limit_usd to null for runtime-only detection. Usage includes unrelated apps and can lag or differ from credits. This is not a spending cap. Configure provider budgets separately. A missing billing report leaves request-based routing active.

A shared on-demand /health probe waits for loading and caches readiness for 120 seconds. [Modal result redirects](https://modal.com/docs/guide/webhook-timeouts) are followed as GET only on the original origin. HTTP 402 and recognized credit failures mark exhaustion until next UTC month. Auth, generic 403/429, missing endpoints, gateway errors and transport failures cool down for 90 seconds. Ordinary request errors return directly. The router tries each eligible workspace once and sticks with a successful fallback until failure or reset. All unavailable returns 503. A retry before first output can duplicate upstream compute. Once SSE starts, a broken stream must be retried by the client.

To stop these deployments immediately after testing, run the following in a separate shell. Redeploy before using them again. Volumes and tokens persist.

~~~powershell
foreach ($p in 'workspace-1','workspace-2','workspace-3','workspace-4') {
  $env:MODAL_PROFILE=$p
  modal app stop qwen38-27b-q8 --env main --yes
  modal app list --env main
}
~~~

## Independent vLLM FP8 experiment

The llama.cpp commands above retain their behavior. The new path uses the exact
cbert33 FP8-KV-Calibrated revision `be66eb9b193b4aa9879bc13c391e8960a46f762b`,
not a conversion of the Q8_0 GGUF. It has its own app `qwen38-27b-q8-vllm`,
Volume `qwen38-fp8-cbert33`, credentials `local_vllm.json`, and local port 4001.
Both backends expose the alias `qwen38-27b-q8` for comparison.

```powershell
# Deploy only workspace-1; builds and downloads are CPU-only. No inference yet.
python deploy_vllm.py --profile workspace-1
# This deliberately wakes one GPU, tests auth/OpenAI/Anthropic/tools, and stops
# ONLY qwen38-27b-q8-vllm in a finally block. Check out/vllm_smoke.json afterward.
python smoke_vllm.py --profile workspace-1
# Redeploy after a smoke test stopped the app, then run the local gateway:
python deploy_vllm.py --profile workspace-1
python router.py --config config.vllm.example.json --local local_vllm.json
# In another PowerShell window, launch Claude Code:
& .\run_claude_vllm.ps1
```

To customize, copy `config.vllm.example.json` to `config.vllm.json` and pass that
filename to the router. The launcher prefers it automatically. For another
workspace, deploy explicitly with `--profile`, then add that profile to this
config's `profiles` list. Deployment never automatically rolls out to all four
profiles. Entries in `local_vllm.json` have `backend: "vllm"`; missing `backend`
means llama.cpp, preserving the original `local.json` schema. The shared router
still applies sticky failover, health caching, credit exhaustion detection and
workspace-level billing exclusions. There is no cross-workspace KV sharing.

The pinned runtime is `vllm/vllm-openai:v0.34.0` (CUDA 13.0.3, Python 3.12).
The [release source](https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/models/qwen3_5)
contains the native Qwen3_5 architecture, GatedDeltaNet and MTP loader. No
`trust_remote_code` is enabled. Individual pinned HF files are downloaded on CPU
using `hf_hub_download`; no `snapshot_download`, GPU snapshots or model conversion.
The complete safetensors index is retained, so KV scales, protected norms and
MTP companion weights are loaded through the ordinary safetensors loader.
MTP tensors are skipped by the target model when MTP is off. No separate
KV-scale path flag is needed; `--kv-cache-dtype fp8_e4m3` selects the calibrated
cache format. Runtime scale application remains a live-validation item.

Default capacity: one RTX PRO 6000, four active sequences, 252,000 **total tokens
per request** (input plus output), FP8 KV, prefix caching, chunked prefill with a
4096-token batch, eager execution, 90% memory budget, one maximum container,
zero minimum containers, and 60-second idle scale-down. Live startup profiling on
an RTX PRO 6000 (95.03 GiB) measured `32.71 GiB` for loaded model weights
and `50.56 GiB` (`1,561,796` tokens, `6.20x` at 252,000 tokens/request) of GPU KV
cache at `0.90` utilization, leaving `7.78 GiB` free headroom. Four simultaneous
full-length contexts fit comfortably in KV capacity, though 4x252k stress latency
and long-context recall were not benchmarked yet. Prefix caching of hybrid state
has checkpoint-boundary restrictions. Eager execution lowers graph startup/memory
cost for this research path; benchmark graph mode separately if desired.

If profiling shows insufficient cache, set `$env:QWEN_VLLM_MAX_SEQS='2'` before
redeploying. To keep four long contexts with more memory, set
`$env:QWEN_VLLM_GPU='H200'` before redeploying; H200 is an untested 141 GB option
and changes cost. MTP is **off by default**. Experimental opt-in is
`$env:QWEN_VLLM_MTP_TOKENS='3'` before deployment. It uses the built-in head with
`method=mtp`, and needs a separate correctness/acceptance test; do not assume
greedy outputs match non-speculative decoding. Clear these environment variables
to restore defaults.

Anthropic requests are translated locally only for vLLM backends. Supported:
system/text messages, client tools and parallel calls, tool results and errors,
tool_choice, stop sequences, max_tokens, non-streaming replies and SSE.
Text streams incrementally; tool argument/name fragments are buffered until
completion to preserve valid parallel calls. A broken stream emits an error and
is never replayed after output starts. OpenAI requests pass through. Anthropic
count_tokens is a local UTF-8-byte/3 estimate including tool schemas, marked by
`X-Token-Count-Method`; it is not tokenizer-accurate and never wakes the GPU.
Cache-control hints do not reserve cache; engine prefix caching handles reuse.
Anthropic thinking settings/signatures are not portable: the adapter disables
Qwen thinking and drops historical thinking blocks. Image/document/server tools
are rejected. This is core Messages compatibility, not every Claude beta API.

Modal proxy-token authentication protects **every remote route**, including
health; `deploy_vllm.py` automatically calls `proxy_tokens.allow(token_id, "main")`
for newly created scoped proxy tokens. The local gateway separately requires its
API key. No tokens are logged or committed. Keep `local_vllm.json` private. To
stop this experiment manually:

```powershell
$env:MODAL_PROFILE='workspace-1'
python -m modal app stop qwen38-27b-q8-vllm --env main --yes
python -m modal app list --env main
```

Run `python -m unittest -v` for regression tests. For A/B comparison, run the two
gateways on ports 4000/4001 and send identical OpenAI prompts, temperature and
output limits; record cold start, prefill/decode timing, usage, tool correctness
and long-context recall separately. Do not infer FP8 quality from the GGUF name.
