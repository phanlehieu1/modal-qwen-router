$ErrorActionPreference = "Stop"
$settings = Join-Path $PSScriptRoot "config.vllm.json"
if (!(Test-Path $settings)) { $settings = Join-Path $PSScriptRoot "config.vllm.example.json" }
$port = (Get-Content -Raw $settings | ConvertFrom-Json).port
$key = (Get-Content -Raw (Join-Path $PSScriptRoot "local_vllm.json") | ConvertFrom-Json).key
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:$port"
$env:ANTHROPIC_API_KEY = $key
$env:ANTHROPIC_AUTH_TOKEN = $key
$env:OPENAI_BASE_URL = "$env:ANTHROPIC_BASE_URL/v1"
$env:OPENAI_API_KEY = $key
$env:API_TIMEOUT_MS = "3600000"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
if ($MyInvocation.InvocationName -ne '.') { & claude @args }
