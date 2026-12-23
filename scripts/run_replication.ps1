#!/usr/bin/env pwsh
# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
<#
.SYNOPSIS
    Fit selected models, run comparisons, render reports and upload model output.

.DESCRIPTION
    The default scope selects publication-required roles from the catalogue.
    -Scope all selects every registered model. Each fit runs in its own process;
    -MaxParallel and -MinFreeGB limit new launches. The memory check cannot
    prevent a running fit from exceeding available memory.

    Reuse complete fits only when the requested definition, data, implementation
    and sampling tier are compatible. Failures stop dependent phases. Separate
    fit, comparison, render and upload flags allow checked output to be reused.
    Logs include a run log, per-model stdout/stderr and a status TSV.

    -Detach starts a child process independent of this terminal, on Windows only.
    System shutdown, process termination and host session policy can still stop it.

    The driver defaults AZURE_TOKEN_CREDENTIALS to dev and respects an existing
    value. This restricts credential discovery to developer credentials; it does
    not guarantee selection of the Azure CLI login. Ensure the selected identity
    has the required blob permissions before enabling uploads.

.EXAMPLE
    ./scripts/run_replication.ps1 -Config rep

.EXAMPLE
    # Fit the Down syndrome models three at a time, rendering each model report
    # as its own fit completes, and stop before the publication phases.
    ./scripts/run_replication.ps1 -Config rep -MaxParallel 3 -RenderOnFit -NoDescriptives -NoCompare -NoRender -NoUpload -Models vg01,vg02,vg05,vg20,vg10,vg07,vg08,vg09,vg15,vg14,vg16,vg19,vg22
#>
[CmdletBinding()]
param(
    # Sampling config: dev | test | rep | rep-lite.
    [string]   $Config = 'rep',
    # Model keys to run. Defaults to the models -Scope selects.
    [string[]] $Models,
    # Which models the default list covers when -Models is not given.
    #   publication - models whose catalogue role requires a publication-valid
    #                 fit (models of record, TD references, and anything not yet
    #                 classified, which fails closed). The default: a
    #                 development step supplies no reported number, so refitting
    #                 it buys nothing publishable.
    #   all         - every registered model, including development steps.
    #                 Use for a true full replication run.
    [ValidateSet('publication', 'all')]
    [string]   $Scope = 'publication',
    # Output root; overrides $env:DSE_VOCAB_GROWTH_OUTPUT_DIR.
    [string]   $OutputDir,
    # Where to write run logs. Default: <output>/replication-logs.
    [string]   $LogDir,
    # Repository checkout to run against. Defaults to the parent of scripts/,
    # resolved from this script's location, regardless of the working directory.
    # Override to drive a checkout from a copy of this script held elsewhere.
    [string]   $RepoRoot,
    # How many models to fit concurrently.
    [int]      $MaxParallel = 1,
    # Hold a new fit back while available memory is below this and one is running.
    [double]   $MinFreeGB = 16,
    # Trace persistence tier passed to fit_model.py: full | compact | minimal.
    [ValidateSet('full', 'compact', 'minimal')]
    [string]   $TracePersistence,
    # Render each model's report as part of its own fit, rather than in the
    # render phase. A render failure then leaves the fit complete and retryable.
    [switch]   $RenderOnFit,
    # Skip the `uv sync --locked` preflight.
    [switch]   $NoSync,
    # Refit even where compatible complete output exists.
    [switch]   $Fresh,
    # Rebuild comparisons and rendered reports even when checked outputs exist.
    [switch]   $FreshReports,
    # Also run kfold_loso.py (expensive; refits per fold).
    [switch]   $IncludeKfold,
    # Also run the historical model comparisons (loo_compare, loso_compare and
    # compare_models), which read VG05 and VG07-VG10. Use it only for a
    # deliberate historical replication with those fits in the output root.
    [switch]   $HistoricalCompare,
    [switch]   $NoDescriptives,
    [switch]   $NoFit,
    [switch]   $NoCompare,
    [switch]   $NoRender,
    [switch]   $NoUpload,
    # Proceed from a dirty checkout. Fits made this way record dirty provenance
    # and are refused by check_fit.py --purpose publish, so this is for local
    # development runs only.
    [switch]   $AllowDirty,
    # Let fits replace a registered model's fit of record made under another
    # executable-code signature (fit_model.py --replace-model-of-record). A
    # refit cycle passes it deliberately; without it such a fit is refused at
    # launch, so a stray run cannot overwrite the published set (issue #362).
    [switch]   $ReplaceModelOfRecord,
    # Re-launch disowned and return immediately. Windows only.
    [switch]   $Detach
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Continue'

# ---------------------------------------------------------------------------
# Child process arguments
# ---------------------------------------------------------------------------
# Start-Process joins -ArgumentList with spaces and adds no quotes, so quote each
# argument here. Backslashes need doubling only before a quote.
function Join-ProcessArguments([object[]] $Arguments) {
    $quoted = foreach ($argument in $Arguments) {
        '"' + ([string]$argument -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
    }
    return $quoted -join ' '
}

# The arguments that repeat this run in a detached child: everything the caller
# passed except -Detach, with the checkout as resolved.
function Get-DetachedArguments([System.Collections.IDictionary] $Bound, [string] $Checkout) {
    $arguments = @('-RepoRoot', $Checkout)
    foreach ($name in $Bound.Keys) {
        if ($name -in 'Detach', 'RepoRoot') { continue }
        $value = $Bound[$name]
        if ($value -is [switch]) {
            if ($value) { $arguments += "-$name" }
        }
        else { $arguments += @("-$name", ($value -join ',')) }
    }
    return $arguments
}

if ($Detach -and -not $IsWindows) {
    Write-Error ('-Detach works only on Windows. On a campaign VM use scripts/vm/campaign.sh launch; ' +
        'elsewhere start this script with nohup and a trailing &.')
    exit 1
}

# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------
$ProvisionalSync = $false
switch -Regex ($Config) {
    '^(dev|development|test|testing)$'                          { $ProvisionalSync = $true }
    '^(rep|report|reporting|rep-lite|reporting-lite|rep_lite)$' { $ProvisionalSync = $false }
    default { Write-Error "Unknown sampling config: $Config"; exit 1 }
}
if ($ProvisionalSync -and -not $NoUpload) {
    Write-Warning 'Development/test replication does not publish; disabling upload.'
    $NoUpload = [switch]$true
}

# ---------------------------------------------------------------------------
# Paths + project environment (a disowned child inherits no activation)
# ---------------------------------------------------------------------------
$Repo = if ($RepoRoot) { (Resolve-Path $RepoRoot).Path } else { (Resolve-Path (Join-Path $PSScriptRoot '..')).Path }
if (-not (Test-Path (Join-Path $Repo 'pyproject.toml'))) {
    Write-Error "No pyproject.toml at $Repo; pass -RepoRoot to point at the checkout."
    exit 1
}
Set-Location $Repo

# Exact replication must start from a clean checkout. Check before creating logs
# or fitted output so the preflight itself cannot dirty the repository.
$gitStatus = (& git status --porcelain --untracked-files=normal) -join [Environment]::NewLine
if ($LASTEXITCODE -ne 0) { Write-Error 'Could not inspect Git checkout state.'; exit 1 }
if ($gitStatus.Trim()) {
    if ($AllowDirty) {
        Write-Warning "Proceeding from a dirty checkout (-AllowDirty). Fits will record dirty provenance and cannot be published:"
        Write-Warning $gitStatus
    }
    else {
        Write-Error "Replication requires a clean Git checkout; commit, stash, or remove these changes:"
        Write-Error $gitStatus
        exit 1
    }
}

# Install exactly what uv.lock records. --locked fails on a stale lockfile rather
# than resolving something other than what was reviewed; an exact replication run
# must not silently move its own dependencies.
if (-not $NoSync) {
    & uv sync --locked
    if ($LASTEXITCODE -ne 0) { Write-Error 'uv sync --locked failed'; exit 1 }
}

# Activation by PATH rather than the activate script: the same PATH reaches the
# bare `quarto render` calls, which resolve their Jupyter kernel from PATH
# independently of the interpreter running the fits.
$Venv    = Join-Path $Repo '.venv'
$VenvBin = if ($IsWindows) { Join-Path $Venv 'Scripts' } else { Join-Path $Venv 'bin' }
$VenvPy  = if ($IsWindows) { Join-Path $VenvBin 'python.exe' } else { Join-Path $VenvBin 'python' }
if (-not (Test-Path $VenvPy)) {
    Write-Error "No project environment at $Venv; run 'uv sync --locked'."
    exit 1
}
$env:VIRTUAL_ENV = $Venv
$env:PATH        = $VenvBin + [IO.Path]::PathSeparator + $env:PATH

# The console progress output uses glyphs cp1252 cannot encode; UTF-8 mode
# renders them rather than degrading them to '?'.
$env:PYTHONUTF8 = '1'

# Flush Python logs promptly so progress and failures remain visible.
$env:PYTHONUNBUFFERED = '1'

# Pin each chain to one thread when fitting a pool. Every fit already runs its
# own chains in parallel, so a pool of them oversubscribes the box through the
# BLAS/OpenMP thread pools unless these are held at 1 -- the pitfall recorded
# under "Parallel fitting" in docs/runbooks/full-refit.md. A caller who has set
# them deliberately keeps their value.
if ($MaxParallel -gt 1) {
    foreach ($threadVar in 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS') {
        if (-not (Get-Item "env:$threadVar" -ErrorAction SilentlyContinue)) {
            Set-Item -Path "env:$threadVar" -Value '1'
        }
    }
}

# Output root: -OutputDir wins over env, which wins over repo-local output/.
if ($OutputDir) { $env:DSE_VOCAB_GROWTH_OUTPUT_DIR = $OutputDir }
$OutRoot = if ($env:DSE_VOCAB_GROWTH_OUTPUT_DIR) { $env:DSE_VOCAB_GROWTH_OUTPUT_DIR } else { Join-Path $Repo 'output' }
if (-not $LogDir) { $LogDir = Join-Path $OutRoot 'replication-logs' }

# Blob upload credential fix (see .DESCRIPTION); respect a caller override.
if (-not $env:AZURE_TOKEN_CREDENTIALS) { $env:AZURE_TOKEN_CREDENTIALS = 'dev' }

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$RunTs = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')

# ---------------------------------------------------------------------------
# Detach: re-launch disowned, decoupled from this session. Done before the
# per-run dir is created so the parent leaves no orphan run dir.
# ---------------------------------------------------------------------------
if ($Detach -and -not $env:_REPL_DETACHED) {
    $childArgs = @('-NoProfile', '-File', $PSCommandPath) + (Get-DetachedArguments $PSBoundParameters $Repo)
    $env:_REPL_DETACHED = '1'
    $outFile = Join-Path $LogDir "detached-$RunTs.out"
    $child = Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList (Join-ProcessArguments $childArgs) -RedirectStandardOutput $outFile -RedirectStandardError "$outFile.err" -PassThru -WindowStyle Hidden
    if (-not $child) { Write-Error 'Could not start the detached replication run.'; exit 1 }
    Write-Host "Detached replication run started (pid $($child.Id))."
    Write-Host "  Follow: Get-Content -Wait '$LogDir/latest/run.log'"
    exit 0
}

# ---------------------------------------------------------------------------
# Per-run log dir + status file (only the actual worker gets here)
# ---------------------------------------------------------------------------
$RunDir = Join-Path $LogDir "run-$RunTs"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$Latest = Join-Path $LogDir 'latest'
# A directory symlink needs Developer Mode or elevation on Windows; a junction
# does not, and a plain text pointer works where neither is available.
try {
    if (Test-Path $Latest) { Remove-Item $Latest -Force -Recurse -ErrorAction Stop }
    $linkType = if ($IsWindows) { 'Junction' } else { 'SymbolicLink' }
    New-Item -ItemType $linkType -Path $Latest -Target $RunDir -ErrorAction Stop | Out-Null
}
catch {
    Set-Content -Path (Join-Path $LogDir 'latest.txt') -Value $RunDir
}

$Log       = Join-Path $RunDir 'run.log'
$StatusTsv = Join-Path $RunDir 'status.tsv'
New-Item -ItemType File -Force -Path $StatusTsv | Out-Null
$script:RunFailed = $false

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
function Get-Ts { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }

function Write-Log([string] $Message) {
    $line = "[$(Get-Ts)] $Message"
    Write-Host $line
    Add-Content -Path $script:Log -Value $line
}

function Add-Mark([string] $Name, [string] $State, [string] $Detail = '') {
    $tab = "`t"
    Add-Content -Path $script:StatusTsv -Value ($Name + $tab + $State + $tab + (Get-Ts) + $tab + $Detail)
}

# Run one synchronous step, appending its output to the run log.
function Invoke-Step([string] $Name, [string] $Exe, [string[]] $StepArgs) {
    $t0 = Get-Date
    Write-Log ">>> START $Name :: $Exe $($StepArgs -join ' ')"
    & $Exe @StepArgs *>> $script:Log
    $rc = $LASTEXITCODE
    $secs = [int]((Get-Date) - $t0).TotalSeconds
    if ($rc -eq 0) {
        Write-Log "<<< OK    $Name (${secs}s)"
        Add-Mark $Name 'OK' "${secs}s"
        return $true
    }
    $script:RunFailed = $true
    Write-Log "!!! FAIL  $Name rc=$rc (${secs}s)"
    Add-Mark $Name "FAIL rc=$rc" "${secs}s"
    return $false
}

function Write-Summary {
    Write-Log '===== RUN ENDED ====='
    Write-Log 'Status summary:'
    if (Test-Path $script:StatusTsv) {
        foreach ($row in Get-Content $script:StatusTsv) {
            $f = $row -split "`t"
            if ($f.Count -ge 4) { Write-Log ('  {0,-22} {1,-14} {2}' -f $f[0], $f[1], $f[3]) }
        }
    }
    $marker = if ($script:RunFailed) { 'FAILED' } else { 'SUCCESS' }
    New-Item -ItemType File -Force -Path (Join-Path $script:RunDir $marker) | Out-Null
}

function Stop-IfFailed {
    if ($script:RunFailed) {
        Write-Log 'Stopping before downstream phases because at least one required step failed.'
        Write-Summary
        exit 1
    }
}

# Available physical memory in GB, or $null where it cannot be determined, in
# which case the memory gate is simply not applied.
function Get-AvailableMemoryGB {
    try {
        if ($IsWindows) {
            return [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
        }
        if ($IsLinux -and (Test-Path '/proc/meminfo')) {
            $line = Get-Content /proc/meminfo | Where-Object { $_ -match '^MemAvailable:' } | Select-Object -First 1
            if ($line) { return [math]::Round((($line -split '\s+')[1] / 1MB), 1) }
        }
        if ($IsMacOS) {
            $stat  = & vm_stat
            $free  = (($stat | Where-Object { $_ -match '^Pages free:' })     -replace '\D', '')
            $inact = (($stat | Where-Object { $_ -match '^Pages inactive:' }) -replace '\D', '')
            # Apple Silicon pages are 16 KiB, not 4 KiB; vm_stat's header states the size.
            $page  = if ($stat[0] -match 'page size of (\d+) bytes') { [double]$Matches[1] } else { 4096 }
            if ($free) { return [math]::Round(((([double]$free + [double]$inact) * $page) / 1GB), 1) }
        }
    }
    catch { }
    return $null
}

# Is model <key> complete and exactly compatible with this replication run?
function Test-CompatibleFit([string] $Model) {
    & uv run python scripts/check_fit.py $Model --config $script:Config --purpose resume --output-dir $script:OutRoot *>> $script:Log
    return ($LASTEXITCODE -eq 0)
}

# ---------------------------------------------------------------------------
# Resolve the model list from the catalogue (single source of truth) unless
# given. -Scope publication drops the roles that supply no reported number, so
# the default run is the one that makes something publishable rather than the
# one that refits everything; -Scope all restores the whole registry.
# ---------------------------------------------------------------------------
$excludedModels = @()
if (-not $Models -or $Models.Count -eq 0) {
    if ($Scope -eq 'all') {
        $expr = 'from vocab_growth.models.definitions import MODEL_REGISTRY; print(" ".join(MODEL_REGISTRY))'
    } else {
        $expr = 'from vocab_growth.models.catalogue import publication_models; print(" ".join(publication_models()))'
    }
    $selected = & uv run python -c $expr
    if ($LASTEXITCODE -ne 0 -or -not $selected) { Write-Error "Could not enumerate models for -Scope $Scope"; exit 1 }
    $Models = $selected.Trim() -split '\s+'

    if ($Scope -ne 'all') {
        # Name what was left out, with its role. A run that silently fitted a
        # subset is the defect `tests/test_runbook_model_lists.py` exists for;
        # narrowing the default deliberately must not reintroduce it quietly.
        $skipExpr = 'from vocab_growth.models.catalogue import CATALOGUE; print(" ".join(f"{k}:{m.role.value}" for k, m in CATALOGUE.items() if not m.role.publication_required))'
        $excluded = & uv run python -c $skipExpr
        if ($LASTEXITCODE -eq 0 -and $excluded) { $excludedModels = $excluded.Trim() -split '\s+' }
    }
}
# Accept a single comma-joined string as well as a real array: the -Detach
# re-launch passes one argument, and so do most shells.
$Models = @($Models | ForEach-Object { $_ -split ',' } | Where-Object { $_ } | ForEach-Object { $_.Trim().ToLower() })

Write-Log '===== REPLICATION RUN START ====='
Write-Log "config=$Config pwsh=$($PSVersionTable.PSVersion) fresh=$($Fresh.IsPresent) output=$OutRoot"
Write-Log "scope=$Scope models: $($Models -join ' ')"
if ($excludedModels.Count -gt 0) {
    Write-Log "excluded by role: $($excludedModels -join ' ')"
}
Write-Log "parallel=$MaxParallel min-free=${MinFreeGB}GB render-on-fit=$($RenderOnFit.IsPresent)"
Write-Log ("phases: descriptives={0} fit={1} compare={2} render={3} upload={4} kfold={5}" -f (-not $NoDescriptives), (-not $NoFit), (-not $NoCompare), (-not $NoRender), (-not $NoUpload), $IncludeKfold.IsPresent)

# 1. Data prep + descriptives
if (-not $NoDescriptives) {
    Invoke-Step 'prepare_data'       'uv' @('run', 'python', 'scripts/prepare_data.py')                | Out-Null
    $descriptiveArgs = @('run', 'python', 'scripts/prepare_report_figures.py', 'descriptives')
    if ($FreshReports) { $descriptiveArgs += '--fresh' }
    Invoke-Step 'descriptive_report' 'uv' $descriptiveArgs | Out-Null
    Stop-IfFailed
}

# 2. Fit each model in its own process, up to -MaxParallel at once. Rendering is
#    a separate retryable phase unless -RenderOnFit folds it into the fit.
$renderedOnFit = [System.Collections.Generic.HashSet[string]]::new()
if (-not $NoFit) {
    $queue = [System.Collections.Generic.Queue[string]]::new()
    foreach ($m in $Models) { $queue.Enqueue($m) }
    $running = [System.Collections.ArrayList]::new()

    while ($queue.Count -gt 0 -or $running.Count -gt 0) {

        # Reap anything that has finished.
        foreach ($job in @($running | Where-Object { $_.Process.HasExited })) {
            $rc   = $job.Process.ExitCode
            $secs = [int]((Get-Date) - $job.Started).TotalSeconds
            if ($rc -eq 0) {
                if ($RenderOnFit) { [void]$renderedOnFit.Add($job.Model) }
                Write-Log "<<< OK    fit_$($job.Model) (${secs}s)"
                Add-Mark "fit_$($job.Model)" 'OK' "${secs}s"
            }
            else {
                $script:RunFailed = $true
                Write-Log "!!! FAIL  fit_$($job.Model) rc=$rc (${secs}s) -- see $($job.OutFile)"
                Add-Mark "fit_$($job.Model)" "FAIL rc=$rc" "${secs}s"
            }
            $running.Remove($job)
        }

        # Launch while there is a free slot, work left, and memory to spare.
        while ($queue.Count -gt 0 -and $running.Count -lt $MaxParallel) {
            $free = Get-AvailableMemoryGB
            if ($running.Count -gt 0 -and $null -ne $free -and $free -lt $MinFreeGB) {
                Write-Log "Holding: ${free}GB free is below the ${MinFreeGB}GB floor with $($running.Count) fit(s) running."
                break
            }

            $model = $queue.Dequeue()
            if (-not $Fresh -and (Test-CompatibleFit $model)) {
                Write-Log "=== SKIP fit_$model (complete compatible fit; use -Fresh to refit) ==="
                Add-Mark "fit_$model" 'SKIP'
                continue
            }

            $fitArgs = @('run', 'python', 'scripts/fit_model.py', $model, '--config', $Config, '--output-dir', $OutRoot)
            if ($RenderOnFit)      { $fitArgs += '--render' }
            if ($ReplaceModelOfRecord) { $fitArgs += '--replace-model-of-record' }
            if ($FreshReports)     { $fitArgs += '--force-render' }
            if ($TracePersistence) { $fitArgs += @('--trace-persistence', $TracePersistence) }

            $outFile = Join-Path $RunDir "fit_$model.out"
            $errFile = Join-Path $RunDir "fit_$model.err"
            Write-Log ">>> START fit_$model :: uv $($fitArgs -join ' ')"
            $proc = Start-Process -FilePath 'uv' -ArgumentList (Join-ProcessArguments $fitArgs) -NoNewWindow -PassThru -RedirectStandardOutput $outFile -RedirectStandardError $errFile
            [void]$running.Add([pscustomobject]@{
                    Model   = $model
                    Process = $proc
                    Started = (Get-Date)
                    OutFile = $outFile
                })
        }

        if ($queue.Count -gt 0 -or $running.Count -gt 0) { Start-Sleep -Seconds 15 }
    }
    Stop-IfFailed
}

# Verify all inputs before read-only comparisons or publication. This also
# protects -NoFit runs from consuming stale or development-quality traces.
if (-not ($NoCompare -and $NoRender -and $NoUpload)) {
    Invoke-Step 'validate_models' 'uv' (@('run', 'python', 'scripts/check_fit.py') + $Models + @('--config', $Config, '--purpose', 'resume', '--output-dir', $OutRoot)) | Out-Null
    Stop-IfFailed
}

# 3. Read-only comparisons (consume fitted traces / summaries).
if (-not $NoCompare) {
    # The substantive DS/TD comparisons the comparison book reads (reporting
    # plan of 12 December 2026, #415). compare_ds_td_re's comprehension token
    # replaces the deprecated compare_ds_td, compare_ds_td_latency and
    # compare_ds_td_q_overlap shims, which each reran it. Each entry is a script
    # name followed by its arguments.
    $cmp = @('compare_ds_td_trajectories', 'compare_ds_td_expressive',
             'compare_ds_td_re spoken understood comprehension')
    if ($HistoricalCompare) { $cmp = @('loo_compare', 'loso_compare', 'compare_models') + $cmp }
    if ($IncludeKfold) { $cmp += 'kfold_loso' }
    foreach ($c in $cmp) {
        $words = @($c -split ' ')
        $cmpArgs = @('run', '--no-sync', 'python', 'scripts/resume_comparison.py', "$($words[0]).py") +
                   @($words | Select-Object -Skip 1) + @('--output-dir', $OutRoot)
        if ($FreshReports) { $cmpArgs += '--fresh' }
        Invoke-Step "cmp_$($words[0])" 'uv' $cmpArgs | Out-Null
    }
    Stop-IfFailed
}

# 4. Retry model-output rendering, sync figures, then render the combined reports.
if (-not $NoRender) {
    foreach ($m in $Models) {
        $renderArgs = @('run', 'python', 'scripts/fit_model.py', $m, '--config', $Config, '--render-only', '--output-dir', $OutRoot)
        if ($FreshReports -and -not $renderedOnFit.Contains($m)) { $renderArgs += '--force-render' }
        Invoke-Step "render_model_$m" 'uv' $renderArgs | Out-Null
    }
    Stop-IfFailed
    $syncArgs = @('run', 'python', 'scripts/sync_report_figures.py', '--config', $Config, '--output-dir', $OutRoot)
    if ($ProvisionalSync) { $syncArgs += '--allow-provisional' }
    Invoke-Step 'sync_figures'      'uv'     $syncArgs                                | Out-Null
    # Everything the report needs that is not model output (introduction
    # illustrations, the methods chapter's prior figures, placeholders for any
    # figure still absent): the sync neither validates nor regenerates these.
    $figureArgs = @('run', 'python', 'scripts/prepare_report_figures.py', 'illustrations', 'priors', 'pending')
    if ($FreshReports) { $figureArgs += '--fresh' }
    Invoke-Step 'prepare_figures' 'uv' $figureArgs | Out-Null
    foreach ($target in 'docs/report', 'docs/comparison/index.qmd') {
        $bookArgs = @('run', '--no-sync', 'python', 'scripts/render_reports.py', $target, '--output-dir', $OutRoot)
        if ($FreshReports) { $bookArgs += '--force' }
        $name = if ($target -eq 'docs/report') { 'render_report' } else { 'render_comparison' }
        Invoke-Step $name 'uv' $bookArgs | Out-Null
    }
    Stop-IfFailed
}

# 5. Upload model output (traces excluded), per-model so one failure is isolated.
if (-not $NoUpload) {
    foreach ($m in $Models) {
        Invoke-Step "upload_$m" 'uv' @('run', 'python', 'scripts/upload.py', $m, '--config', $Config) | Out-Null
    }
    Stop-IfFailed
}

Write-Log '===== REPLICATION RUN COMPLETE ====='
Write-Summary
exit $(if ($script:RunFailed) { 1 } else { 0 })
