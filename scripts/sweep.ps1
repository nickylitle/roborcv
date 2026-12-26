# Bug sweep: a fresh AI for every few functions tests their inputs and outputs and reports bugs. It fixes nothing.
# Run it from the repository folder. Stop with Ctrl+C; run it again to carry on where it stopped.
#   powershell -ExecutionPolicy Bypass -File scripts\sweep.ps1 -Only uncertainty     one module, to try it
#   powershell -ExecutionPolicy Bypass -File scripts\sweep.ps1                       everything
# Needs the claude command, logged in. Results: ..\roborcv-sweep\sweep\*.md, tests in tests\sweep there.
param([string]$Only = "", [string]$Model = "sonnet", [string]$Effort = "medium", [int]$PerAI = 8, [int]$Max = 0)
$repo = (Get-Location).Path
$py = Join-Path $repo ".venv\Scripts\python.exe"
$work = Join-Path (Split-Path $repo) "roborcv-sweep"          # its own copy: your checkout is not touched
if (-not (Test-Path $py)) { Write-Host "Run this from the roborcv folder that has .venv"; exit 1 }
if (-not (Test-Path $work)) { git worktree add -b sweep $work main; if ($LASTEXITCODE) { exit 1 } }
Set-Location $work
New-Item -ItemType Directory -Force sweep, tests\sweep | Out-Null
$env:ROBORCV_WORKERS = "2"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false     # else signs in the reports come out garbled
$pyb = $py -replace '\\', '/'

# the jobs: "file|name|functions", at most $PerAI functions each, in file order
$list = @'
import ast, glob, sys
n = int(sys.argv[1])
for p in sorted(glob.glob('roborcv/**/*.py', recursive=True) + glob.glob('scripts/*.py')):
    p = p.replace('\\', '/')
    out = []
    def walk(node, pre):
        for x in node.body:
            if isinstance(x, ast.ClassDef): walk(x, pre + x.name + '.')
            elif isinstance(x, ast.FunctionDef): out.append(pre + x.name)
    walk(ast.parse(open(p, encoding='utf-8').read()), '')
    for i in range(0, len(out), n):
        print(p, p[:-3].replace('roborcv/', '').replace('/', '_') + '_%d' % (i // n + 1), ', '.join(out[i:i + n]), sep='|')
'@
$list | Out-File -Encoding ascii sweep\jobs.py
$jobs = @(& $py sweep\jobs.py $PerAI | Where-Object { $_ -match [regex]::Escape($Only) })
$todo = @($jobs | Where-Object { -not (Test-Path ("sweep\" + $_.Split('|')[1] + ".md")) })
Write-Host "$($jobs.Count) jobs, $($todo.Count) left, model $Model"
$done = 0
foreach ($job in $todo) {
    if ($Max -and $done -ge $Max) { break }
    $file, $name, $funcs = $job.Split('|')
    $prompt = @"
# Goal
Find the real bugs in these functions of ${file}: $funcs
A real bug is a wrong result or a crash on input that a caller can really send.

# Context
- roborcv measures robot fights from video and sound. People design robots with its numbers, so a number that is
  wrong without any warning is worse than a crash.
- A function's docstring says what should go in and come out. Its callers show what it really gets.
- Other AIs check the other functions. Yours are only the ones listed above.

# Rules
- Read each function, its docstring and its callers (Grep) before you test it.
- Test normal input, then the edges its callers can produce: empty arrays, NaN, one element, wrong order, zero, None.
- Write the tests in tests/sweep/test_$name.py and change no other file. Do not fix bugs.
- Run those tests, and nothing else, with:
  $pyb -m pytest -q -p no:cacheprovider tests/sweep/test_$name.py
- Use small made-up inputs. No network, no video, no files outside a temporary folder. Start no other program.
- If a test fails, decide whether the test or the function is wrong. If it is the test, correct the test.
- Mark a test that shows a real bug with @pytest.mark.xfail(strict=True, reason="...").

# Done when
- Every function listed has tests and a verdict. Use "unclear" if you cannot tell, and say why.
- The last test run has no failures: every test passes, or is an xfail that shows a real bug.
- Your answer has this form and nothing else, one line per function, then the bugs, worst first:
name: ok | BUG | unclear - what was checked, in a few words
## Bugs
file:line - what is wrong, the input that shows it, whether a caller can really send that, how it could change a result
"@
    Write-Host "$(Get-Date -Format HH:mm)  $name"
    $raw = $prompt | claude -p --model $Model --effort $Effort --max-turns 60 --output-format json --strict-mcp-config --no-session-persistence --allowedTools "Read" "Grep" "Glob" "Edit(/tests/sweep/**)" "Bash($pyb -m pytest *)" "PowerShell($pyb -m pytest *)"
    $code = $LASTEXITCODE
    try { $r = ($raw | Out-String) | ConvertFrom-Json } catch { $r = $null }
    if ($code -or -not $r -or $r.is_error -or -not $r.result -or $r.result -match "hit your .*limit") {
        Write-Host "Stopped at $name. Run the same command again to carry on. Answer was:"
        if ($r) { Write-Host $r.subtype $r.result } else { Write-Host ($raw | Out-String) }
        exit 1
    }
    "# $file ($name)`r`n`r`n$($r.result)" | Out-File -Encoding utf8 "sweep\$name.md"
    $done++
}
$bugs = @(Get-ChildItem sweep\*.md | Select-String -CaseSensitive -Pattern ": BUG")
Write-Host "Done: $done this time. $($bugs.Count) functions reported with a bug so far:"
$bugs | ForEach-Object { Write-Host "  $($_.Line)" }
$other = @(git status --porcelain --untracked-files=no)
if ($other) { Write-Host "WARNING: files outside the tests were changed:"; $other | ForEach-Object { Write-Host "  $_" } }
