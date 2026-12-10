param([string]$Command = "help")

$ErrorActionPreference = "Stop"

# Git hooks (tools/githooks): Conventional Commits, eval numbers for prompt/model changes,
# ruff + unit tests before each commit. Set on every run so a fresh clone gets them.
if ((git config --get core.hooksPath) -ne "tools/githooks") { git config core.hooksPath tools/githooks }

switch ($Command) {

    "up" {
        Write-Host "Starting all containers..." -ForegroundColor Cyan
        docker compose up -d
    }

    "down" {
        Write-Host "Stopping all containers..." -ForegroundColor Cyan
        docker compose down
    }

    "rebuild" {
        # Use this when requirements.txt or Dockerfile changes
        Write-Host "Rebuilding backend image and restarting..." -ForegroundColor Cyan
        docker compose up -d --build backend
    }

    "restart" {
        # Use this when only .env changes (no code change, no image rebuild needed)
        Write-Host "Restarting backend container..." -ForegroundColor Cyan
        docker compose restart backend
    }

    "frontend" {
        # Recreate frontend container — needed when nginx.conf or docker-compose volumes change
        Write-Host "Recreating frontend container..." -ForegroundColor Cyan
        docker compose up -d --force-recreate frontend
    }

    "logs" {
        Write-Host "Following backend logs (Ctrl+C to exit)..." -ForegroundColor Cyan
        docker compose logs -f backend
    }

    "test" {
        # Same checks as GitHub CI, in a throwaway container (works whether or not
        # the stack is up). Test deps are not in the image, so install them first.
        # Truncated-file check runs on the host: the backend image has no node for the JS files.
        Write-Host "Checking for truncated files..." -ForegroundColor Cyan
        python tools/check_files.py @(git ls-files)
        if ($LASTEXITCODE -ne 0) { exit 1 }
        Write-Host "Running frontend tests (node --test)..." -ForegroundColor Cyan
        node --test "frontend/tests/*.test.js"
        if ($LASTEXITCODE -ne 0) { exit 1 }
        Write-Host "Running git hook tests (tools/tests)..." -ForegroundColor Cyan
        python -m unittest discover -s tools/tests
        if ($LASTEXITCODE -ne 0) { exit 1 }
        Write-Host "Running lint + tests in a throwaway backend container..." -ForegroundColor Cyan
        # .env.example is mounted so test_config_defaults.py can compare it with config.py.
        docker compose run --rm --no-deps -v "${PWD}/.env.example:/.env.example:ro" backend sh -c "pip install -q --disable-pip-version-check -r requirements-test.txt && ruff check . && ruff format --check . && python -m pytest -q --cov --cov-report=term"
        exit $LASTEXITCODE
    }

    "e2e" {
        # Real Chromium against the running stack (dev.ps1 up first): the fake mic plays a
        # synthesized sentence, the test checks transcript, reply, correction and playback.
        # Local Ollama by default; $env:E2E_LLM = "free" for another provider,
        # $env:E2E_HEADED = "1" to watch. Report: e2e/playwright-report (npx playwright show-report).
        Push-Location e2e
        try {
            if (-not (Test-Path node_modules)) {
                Write-Host "Installing Playwright (first run)..." -ForegroundColor Cyan
                npm ci --no-audit --no-fund
                if ($LASTEXITCODE -ne 0) { exit 1 }
                npx playwright install chromium
                if ($LASTEXITCODE -ne 0) { exit 1 }
            }
            Write-Host "Running end-to-end tests in Chromium..." -ForegroundColor Cyan
            npx playwright test
            $code = $LASTEXITCODE
        } finally { Pop-Location }
        exit $code
    }

    "review" {
        # Judge the last 24 h of conversations in LangSmith, write scores back, open the report.
        # More history: docker compose run --rm --no-deps backend python -m evals.review_traces --hours 168
        Write-Host "Reviewing recent conversations from LangSmith..." -ForegroundColor Cyan
        docker compose run --rm --no-deps backend python -m evals.review_traces
        $report = Get-ChildItem backend/evals/reports/review_*.html -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime | Select-Object -Last 1
        if ($report) { Invoke-Item $report.FullName }
    }

    "studio" {
        Write-Host "Starting LangGraph Studio inside backend container..." -ForegroundColor Cyan
        docker compose restart backend | Out-Null
        Start-Sleep -Seconds 5
        docker exec -d voice-agent-backend sh -c "cd /app && langgraph dev --host 0.0.0.0 --port 2024 > /tmp/studio.log 2>&1"
        Start-Sleep -Seconds 5
        Write-Host ""
        Write-Host "Open Studio:" -ForegroundColor Yellow
        Write-Host "  https://smith.langchain.com/studio/?baseUrl=http://localhost:2024" -ForegroundColor Green
        Write-Host ""
        Write-Host "Logs: docker exec voice-agent-backend cat /tmp/studio.log" -ForegroundColor Gray
    }

    "ngrok" {
        # Start ngrok tunnel on port 3000 in a new window, print the public URL
        if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
            Write-Host "ngrok not found. Install it: winget install ngrok" -ForegroundColor Red
            exit 1
        }
        Write-Host "Starting ngrok tunnel on port 3000..." -ForegroundColor Cyan
        Start-Process powershell -ArgumentList "-NoExit", "-Command", "ngrok http 3000"
        Write-Host ""
        Write-Host "ngrok opened in a new window." -ForegroundColor Green
        Write-Host "Copy the https:// URL from that window and open it on your phone." -ForegroundColor Yellow
        Write-Host "Run '.\dev.ps1 ngrok-stop' to kill the tunnel." -ForegroundColor Gray
    }

    "ngrok-stop" {
        Write-Host "Stopping all ngrok processes..." -ForegroundColor Cyan
        $procs = Get-Process -Name ngrok -ErrorAction SilentlyContinue
        if ($procs) {
            $procs | Stop-Process -Force
            Write-Host "ngrok stopped." -ForegroundColor Green
        } else {
            Write-Host "No ngrok process found." -ForegroundColor Yellow
        }
    }

    "phone" {
        # Start containers + ngrok in one shot
        Write-Host "Starting containers..." -ForegroundColor Cyan
        docker compose up -d
        if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
            Write-Host "Containers up. ngrok not found — install with: winget install ngrok" -ForegroundColor Yellow
            exit 0
        }
        Write-Host "Starting ngrok tunnel on port 3000..." -ForegroundColor Cyan
        Start-Process powershell -ArgumentList "-NoExit", "-Command", "ngrok http 3000"
        Write-Host ""
        Write-Host "Everything started." -ForegroundColor Green
        Write-Host "Copy the https:// URL from the ngrok window and open it on your phone." -ForegroundColor Yellow
    }

    "phone-stop" {
        # Stop ngrok then stop containers
        Write-Host "Stopping ngrok..." -ForegroundColor Cyan
        $procs = Get-Process -Name ngrok -ErrorAction SilentlyContinue
        if ($procs) { $procs | Stop-Process -Force; Write-Host "ngrok stopped." -ForegroundColor Green }
        Write-Host "Stopping containers..." -ForegroundColor Cyan
        docker compose down
    }

    "ps" {
        docker compose ps
    }

    "help" {
        Write-Host ""
        Write-Host "Usage: .\dev.ps1 <command>" -ForegroundColor White
        Write-Host ""
        Write-Host "Daily use:" -ForegroundColor Yellow
        Write-Host "  up           Start all containers"
        Write-Host "  down         Stop all containers"
        Write-Host "  ps           Show container status"
        Write-Host "  logs         Follow backend logs"
        Write-Host ""
        Write-Host "Phone access (ngrok):" -ForegroundColor Yellow
        Write-Host "  phone        Start containers + ngrok tunnel (all-in-one)"
        Write-Host "  phone-stop   Stop ngrok + containers"
        Write-Host "  ngrok        Start ngrok tunnel only (containers already running)"
        Write-Host "  ngrok-stop   Kill ngrok process"
        Write-Host ""
        Write-Host "Development:" -ForegroundColor Yellow
        Write-Host "  rebuild      Rebuild backend image  (use after requirements.txt changes)"
        Write-Host "  restart      Restart backend only   (use after .env changes)"
        Write-Host "  frontend     Recreate frontend      (use after nginx.conf changes)"
        Write-Host "  test         Lint + all tests, same as CI (no running stack needed)"
        Write-Host "  e2e          Browser end-to-end test against the running stack"
        Write-Host "  studio       Start LangGraph Studio"
        Write-Host "  review       Judge recent conversations (LangSmith) and open the report"
        Write-Host ""
        Write-Host "Hot-reload (no command needed):" -ForegroundColor Gray
        Write-Host "  backend/*.py  ->  uvicorn auto-reloads via WatchFiles"
        Write-Host "  frontend/*    ->  nginx serves from volume, refresh browser"
        Write-Host ""
    }

    default {
        Write-Host "Unknown command: $Command" -ForegroundColor Red
        Write-Host "Run .\dev.ps1 help to see available commands."
    }
}
