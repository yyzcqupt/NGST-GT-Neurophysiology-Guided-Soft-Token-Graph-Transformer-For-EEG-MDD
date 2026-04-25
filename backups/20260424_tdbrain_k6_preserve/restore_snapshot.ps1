$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$snapshotRoot = Join-Path $PSScriptRoot "code_snapshot"

$files = @(
  "brain_regions.py",
  "configs.py",
  "dataset.py",
  "losses.py",
  "main.py",
  "metrics.py",
  "model.py",
  "prepare_tdbrain_dataset.py",
  "preprocess.py",
  "train.py",
  "README.md",
  "experiments\\reporting.py",
  "experiments\\run_tdbrain_experiment.py"
)

foreach ($file in $files) {
  $src = Join-Path $snapshotRoot $file
  $dst = Join-Path $repoRoot $file
  $dstDir = Split-Path $dst -Parent
  New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
  Copy-Item $src $dst -Force
}

Write-Host "Snapshot restored from $snapshotRoot"
