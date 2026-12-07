# Live view of the roborcv worker, in its own PowerShell window. Read-only: it never touches the worker.
#   powershell -ExecutionPolicy Bypass -File scripts\worker_watch.ps1
# A job's bar is its time so far against the median time of earlier runs of the same job (same
# command and arguments, e.g. the same fight) in worker.log, else of the same command: an estimate.
param([string]$Root = "$HOME\roborcv_work", [int]$Every = 5, [switch]$Once)

function Get-Typical {
    $start = @{}; $took = @{}
    foreach ($l in Get-Content "$Root\worker.log" -ErrorAction SilentlyContinue) {
        if ($l -match '^(\S+) running ([^:]+): ((\S+).*)$') { $start[$Matches[2]] = @([datetimeoffset]$Matches[1], $Matches[4], $Matches[3]) }
        elseif ($l -match '^(\S+) finished (\S+) exit=0' -and $start.ContainsKey($Matches[2])) {
            $s = $start[$Matches[2]]
            $dt = (([datetimeoffset]$Matches[1]) - $s[0]).TotalSeconds
            $took[$s[1]] += @($dt)            # by command
            $took[$s[2]] += @($dt)            # by command and arguments: the same fight's earlier runs
        }
    }
    $med = @{}
    foreach ($k in $took.Keys) { $v = @($took[$k] | Sort-Object); $med[$k] = $v[[int][math]::Floor($v.Count / 2)] }
    return $med, $start
}

function Format-Min([double]$s) { '{0}:{1:00}' -f [int][math]::Floor($s / 60), [int]($s % 60) }

do {
    $typical, $start = Get-Typical
    $lines = @()
    try {
        $st = Get-Content "$Root\worker_status.json" -Raw | ConvertFrom-Json
        $age = ([datetimeoffset]::UtcNow - [datetimeoffset]$st.time).TotalSeconds
        if ($st.stopped) { $lines += , @('Red', 'WORKER STOPPED (it exited normally)') }
        elseif ($age -gt 30) { $lines += , @('Red', "WORKER NOT RUNNING: no heartbeat for $(Format-Min $age). Start it again; unfinished jobs rerun.") }
        else { $lines += , @('Green', "worker alive  (code $($st.git_head), heartbeat $([int]$age) s ago)") }
        $lines += , @('Gray', '')
        foreach ($f in @($st.running)) {
            $id = $f -replace '\.json$', ''
            if (-not $start.ContainsKey($id)) { $lines += , @('White', "  $id"); continue }
            $el = ([datetimeoffset]::UtcNow - $start[$id][0]).TotalSeconds
            $cmd = if ($typical.ContainsKey($start[$id][2])) { $start[$id][2] } else { $start[$id][1] }
            if ($typical.ContainsKey($cmd)) {
                $pct = [math]::Min(99, 100 * $el / $typical[$cmd])
                $n = [int]($pct / 4)
                $bar = '[' + ('#' * $n) + ('.' * (25 - $n)) + ']'
                $over = if ($el -gt $typical[$cmd]) { '  (longer than usual)' } else { '' }
                $lines += , @('White', ('  {0,-28} {1} {2,3:0}%  {3} of about {4}{5}' -f $id, $bar, $pct, (Format-Min $el), (Format-Min $typical[$cmd]), $over))
            } else {
                $lines += , @('White', ('  {0,-28} {1} so far (no earlier {2} job to compare)' -f $id, (Format-Min $el), $cmd))
            }
        }
        if (-not @($st.running).Count) { $lines += , @('Gray', '  nothing running') }
    } catch { $lines += , @('Red', "cannot read $Root\worker_status.json") }
    $wait = @(Get-ChildItem "$Root\inbox\*.json" -ErrorAction SilentlyContinue | Sort-Object Name)
    $lines += , @('Gray', ''); $lines += , @('Cyan', "waiting: $($wait.Count)")
    foreach ($w in ($wait | Select-Object -First 6)) { $lines += , @('Gray', "  $($w.BaseName)") }
    if ($wait.Count -gt 6) { $lines += , @('Gray', "  ... $($wait.Count - 6) more") }
    $lines += , @('Gray', ''); $lines += , @('Cyan', 'last finished:')
    foreach ($l in (Get-Content "$Root\worker.log" -ErrorAction SilentlyContinue | Select-String 'finished|failed|rejected' | Select-Object -Last 4)) {
        $lines += , @($(if ("$l" -match 'exit=0') { 'Gray' } else { 'Yellow' }), "  $("$l".Substring(11, 8)) UTC $("$l".Substring(26))")
    }
    if (-not $Once) { Clear-Host }
    Write-Host "roborcv worker   $(Get-Date -Format 'HH:mm:ss')   (Ctrl+C closes this view only)"
    foreach ($x in $lines) { Write-Host $x[1] -ForegroundColor $x[0] }
    if (-not $Once) { Start-Sleep -Seconds $Every }
} while (-not $Once)
