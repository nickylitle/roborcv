# roborcv dev sample set: 720p proxies of the fixed cameras for 9 BrettZone fights (~3.2 GB).
# Paste into PowerShell. Files land in %USERPROFILE%\roborcv_samples, named <tournament>__<game>__<camera file>.
# Re-running skips files that already exist. Delete the folder whenever you're done.
$d = "$HOME\roborcv_samples"; New-Item -ItemType Directory -Force $d | Out-Null; Set-Location $d
$b = "https://nhrl-matches.us-east-1.linodeobjects.com/proxy/"
$list = @"
nhrl_sep26pro_3lb EX-f52ef6b2d90c4d37 Cage-7-Overhead-High-2026-09-12_14-57-40.229
nhrl_sep26pro_3lb EX-f52ef6b2d90c4d37 Cage-7-Blue-High-2026-09-12_14-57-41.969
nhrl_sep26pro_3lb EX-f52ef6b2d90c4d37 Cage-7-Red-High-2026-09-12_14-57-40.506
nhrl_dec25_3lb EX-508a6b42b6d44266 Cage-6-Overhead-High-2025-12-06_15-29-03.919
nhrl_dec25_3lb EX-508a6b42b6d44266 Cage-6-Blue-2025-12-06_15-29-03.919
nhrl_dec25_3lb EX-508a6b42b6d44266 Cage-6-Red-2025-12-06_15-29-03.919
nhrl_dec25_3lb W-11 Cage-2-Overhead-High-2025-12-07_01-01-38.007
nhrl_dec25_3lb W-11 Cage-2-Blue-High-2025-12-07_01-01-38.006
nhrl_dec25_3lb W-11 Cage-2-Red-High-2025-12-07_01-01-38.009
nhrl_oct26_12lb W-11 Cage-1-Overhead-High-2026-10-04_00-28-15.367
nhrl_oct26_12lb W-11 Cage-1-Blue-High-2026-10-04_00-28-14.160
nhrl_oct26_12lb W-11 Cage-1-Ceiling-High-2026-10-04_00-28-15.371
nhrl_oct26_12lb W-11 Cage-1-NE-High-2026-10-04_00-28-14.199
nhrl_oct26_12lb W-11 Cage-1-Red-High-2026-10-04_00-28-14.997
nhrl_oct26_12lb W-11 Cage-1-SW-High-2026-10-04_00-28-14.711
nhrl_feb26_12lb W-4 Cage-1-Overhead-High-2026-02-08_02-08-59.483
nhrl_feb26_12lb W-4 Cage-1-Blue-High-2026-02-08_02-08-59.484
nhrl_feb26_12lb W-4 Cage-1-Ceiling-High-2026-02-08_02-08-59.482
nhrl_feb26_12lb W-4 Cage-1-NE-High-2026-02-08_02-08-59.482
nhrl_feb26_12lb W-4 Cage-1-Red-High-2026-02-08_02-08-59.483
nhrl_feb26_12lb W-4 Cage-1-SW-High-2026-02-08_02-08-59.486
nhrl_may26pro_12lb EX-f998b670b6754016 Cage-1-Overhead-High-2026-05-16_17-50-23.854
nhrl_may26pro_12lb EX-f998b670b6754016 Cage-1-Blue-High-2026-05-16_17-50-23.856
nhrl_may26pro_12lb EX-f998b670b6754016 Cage-1-Ceiling-High-2026-05-16_17-50-23.864
nhrl_may26pro_12lb EX-f998b670b6754016 Cage-1-NE-High-2026-05-16_17-50-23.872
nhrl_may26pro_12lb EX-f998b670b6754016 Cage-1-Red-High-2026-05-16_17-50-23.858
nhrl_may26pro_12lb EX-f998b670b6754016 Cage-1-SW-High-2026-05-16_17-50-23.859
nhrl_oct26_30lb W-13 Cage-1-Overhead-High-2026-10-04_00-38-58.061
nhrl_oct26_30lb W-13 Cage-1-Blue-High-2026-10-04_00-38-56.798
nhrl_oct26_30lb W-13 Cage-1-Ceiling-High-2026-10-04_00-38-58.002
nhrl_oct26_30lb W-13 Cage-1-NE-High-2026-10-04_00-38-56.835
nhrl_oct26_30lb W-13 Cage-1-Red-High-2026-10-04_00-38-57.632
nhrl_oct26_30lb W-13 Cage-1-SW-High-2026-10-04_00-38-57.344
nhrl_nov26pro_30lb EX-31b9058def254a0c Cage-1-Overhead-High-2026-11-07_16-15-09.399
nhrl_nov26pro_30lb EX-31b9058def254a0c Cage-1-Blue-High-2026-11-07_16-15-09.393
nhrl_nov26pro_30lb EX-31b9058def254a0c Cage-1-Ceiling-High-2026-11-07_16-15-09.396
nhrl_nov26pro_30lb EX-31b9058def254a0c Cage-1-NE-High-2026-11-07_16-15-09.397
nhrl_nov26pro_30lb EX-31b9058def254a0c Cage-1-Red-High-2026-11-07_16-15-09.400
nhrl_nov26pro_30lb EX-31b9058def254a0c Cage-1-SW-High-2026-11-07_16-15-09.401
nhrl_may26_30lb W-1 Cage-1-Overhead-High-2026-05-02_23-19-56.120
nhrl_may26_30lb W-1 Cage-1-Blue-High-2026-05-02_23-19-56.123
nhrl_may26_30lb W-1 Cage-1-Ceiling-High-2026-05-02_23-19-56.120
nhrl_may26_30lb W-1 Cage-1-NE-High-2026-05-02_23-19-56.121
nhrl_may26_30lb W-1 Cage-1-Red-High-2026-05-02_23-19-56.119
nhrl_may26_30lb W-1 Cage-1-SW-High-2026-05-02_23-19-56.119
"@
$rows = $list -split "`n" | Where-Object { $_.Trim() }
$i = 0
foreach ($r in $rows) {
  $i++
  $t, $g, $f = $r.Trim() -split '\s+'
  $out = "${t}__${g}__${f}_720p.mp4"
  if (Test-Path $out) { continue }
  Write-Host "[$i/$($rows.Count)] $out"
  curl.exe -L --fail --retry 3 -s -o $out "$b${f}_720p.mp4"
}
Write-Host "Done: $((Get-ChildItem $d -Filter *.mp4 | Measure-Object Length -Sum).Sum / 1GB) GB in $d"
