$ErrorActionPreference = 'Stop'

if (-not (Get-Command matlab -ErrorAction SilentlyContinue)) {
    throw 'MATLAB was not found on PATH.'
}

$repositoryRoot = $PSScriptRoot.Replace("'", "''")
& matlab -batch "cd('$repositoryRoot'); results = runtests('tests'); assert(all([results.Passed])); run('examples/run_excavation_example.m');"
if ($LASTEXITCODE -ne 0) {
    throw "MATLAB exited with code $LASTEXITCODE."
}
