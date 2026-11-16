param([int]$Repetitions = 5, [int]$MaxThreads = 8)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra kmeans.cpp -o kmeans.exe
    if ($LASTEXITCODE) { throw "Compilation failed ($LASTEXITCODE)" }
    & ./kmeans.exe --test
    if ($LASTEXITCODE) { throw "Correctness tests failed ($LASTEXITCODE)" }
    $cases = @(
        @{ N=10000; K=8; D=2 },
        @{ N=100000; K=8; D=2 },
        @{ N=500000; K=8; D=2 },
        @{ N=100000; K=4; D=3 },
        @{ N=1000000; K=4; D=3 },
        @{ N=100000; K=32; D=2 },
        @{ N=100000; K=8; D=16 }
    )
    $first = $true
    foreach ($case in $cases) {
        Write-Host "N=$($case.N) K=$($case.K) D=$($case.D)"
        $rows = & ./kmeans.exe $case.N $case.K $case.D $Repetitions $MaxThreads 42
        if ($LASTEXITCODE) { throw "Benchmark failed ($LASTEXITCODE)" }
        if ($first) {
            $rows | Set-Content -Encoding utf8 results.csv
            $first = $false
        } else {
            $rows | Select-Object -Skip 1 | Add-Content -Encoding utf8 results.csv
        }
    }
    & python summarize.py
    if ($LASTEXITCODE) { throw "Summarization failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
