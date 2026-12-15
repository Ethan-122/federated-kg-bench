# 一键复现（Windows / PowerShell 5.1+）：数据准备 → 关系切分 → Local / Centralized / FedE → 汇总
#
# 与 run_all.sh 等价，参数相同：
#   .\run_all.ps1                           # 完整复现（seeds 42 43 44 × clients 3 5 10，约 60-75 分钟）
#   .\run_all.ps1 --quick                   # 链路自检（epochs=2、rounds=2，约 30-60 秒）
#   .\run_all.ps1 --seeds "42 43" --clients "3 10"
#   $env:PYTHON = "C:\Python311\python.exe"; .\run_all.ps1
#
# 幂等：数据已存在跳过下载；切分已存在跳过生成；完整模式下已有日志也跳过。
# 任何一步失败立即退出（$ErrorActionPreference = 'Stop'）。

$ErrorActionPreference = 'Stop'

$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
if ($env:PYTHON) {
    $PYTHON = $env:PYTHON
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PYTHON = 'python'
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PYTHON = 'py'
} else {
    throw '找不到 python，可用 $env:PYTHON 指定解释器路径'
}
$DATA_DIR = Join-Path $ROOT 'data\FB15k-237'
$SPLIT_DIR = Join-Path $ROOT 'data\splits'
$RESULT_DIR = Join-Path $ROOT 'results'

$SEEDS = @('42', '43', '44')
$CLIENTS = @('3', '5', '10')
$QUICK = $false
$SEEDS_SET = $false
$CLIENTS_SET = $false

for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        '--seeds' {
            $SEEDS = $args[$i + 1] -split '\s+'
            $SEEDS_SET = $true
            $i++
        }
        '--clients' {
            $CLIENTS = $args[$i + 1] -split '\s+'
            $CLIENTS_SET = $true
            $i++
        }
        '--quick' { $QUICK = $true }
        { $_ -in '-h', '--help' } {
            Get-Content $MyInvocation.MyCommand.Path -TotalCount 12
            exit 0
        }
        default {
            Write-Error "[error] 未知参数：$($args[$i])"
            exit 2
        }
    }
}

if ($QUICK) {
    $EPOCHS = 2; $ROUNDS = 2; $LOCAL_EPOCHS = 2
    $LOG_DIR = Join-Path $RESULT_DIR 'logs\quick'
    if (-not $SEEDS_SET) { $SEEDS = @('42') }
    if (-not $CLIENTS_SET) { $CLIENTS = @('3') }
} else {
    $EPOCHS = 100; $ROUNDS = 10; $LOCAL_EPOCHS = 10
    $LOG_DIR = Join-Path $RESULT_DIR 'logs'
}
$FEDE_TAG = "r${ROUNDS}x${LOCAL_EPOCHS}"

New-Item -ItemType Directory -Force -Path $LOG_DIR | Out-Null

function Invoke-Run {
    param([string[]]$Command)
    Write-Host "[cmd] $($Command -join ' ')"
    & $Command[0] @($Command[1..($Command.Count - 1)])
    if ($LASTEXITCODE -ne 0) { throw "命令失败（exit=$LASTEXITCODE）：$($Command -join ' ')" }
}

function Invoke-Fkgb {
    param([string[]]$FkgbArgs)
    Invoke-Run (@($PYTHON, '-m', 'fkgb.cli') + $FkgbArgs)
}

$mode = if ($QUICK) { 'quick' } else { 'full' }
Write-Host "experiment=$ROOT"
Write-Host "python=$PYTHON"
Write-Host "mode=$mode seeds=[$($SEEDS -join ' ')] clients=[$($CLIENTS -join ' ')] epochs=$EPOCHS rounds=$ROUNDS local_epochs=$LOCAL_EPOCHS"
Write-Host "logs=$LOG_DIR"

# 1) 数据：已存在则跳过下载（下载后会校验 sha256 与行数）
Write-Host '== 1/5 数据 =='
$hasData = @('train.txt', 'valid.txt', 'test.txt') | ForEach-Object {
    $p = Join-Path $DATA_DIR $_
    (Test-Path $p) -and ((Get-Item $p).Length -gt 0)
}
if ($hasData -notcontains $false) {
    Write-Host "[skip] $DATA_DIR 已存在训练/验证/测试文件"
} else {
    Invoke-Fkgb @('prepare-data', '--data-dir', $DATA_DIR)
}

# 2) 切分：已存在则跳过
Write-Host '== 2/5 关系切分 =='
foreach ($N in $CLIENTS) {
    foreach ($S in $SEEDS) {
        $SPLIT_FILE = Join-Path $SPLIT_DIR "rel_r${N}_seed${S}\split.json"
        if ((Test-Path $SPLIT_FILE) -and ((Get-Item $SPLIT_FILE).Length -gt 0)) {
            Write-Host "[skip] $SPLIT_FILE 已存在"
        } else {
            Invoke-Fkgb @('make-splits', '--mode', 'relation', '--num-clients', $N, '--seed', $S,
                '--data-dir', $DATA_DIR, '--out-dir', $SPLIT_DIR)
        }
    }
}

# 3) Local-only：每个 N、每个 seed
Write-Host '== 3/5 Local-only =='
foreach ($N in $CLIENTS) {
    foreach ($S in $SEEDS) {
        $OUT = Join-Path $LOG_DIR "transe_local_client0_r${N}_seed${S}.json"
        if ((-not $QUICK) -and (Test-Path $OUT) -and ((Get-Item $OUT).Length -gt 0)) {
            Write-Host "[skip] $OUT 已存在"
        } else {
            Invoke-Fkgb @('train', '--data-dir', $DATA_DIR,
                '--split-file', (Join-Path $SPLIT_DIR "rel_r${N}_seed${S}\split.json"), '--client', '0',
                '--epochs', "$EPOCHS", '--seed', $S, '--out', $OUT)
        }
    }
}

# 4) Centralized：每个 seed（与切分无关）
Write-Host '== 4/5 Centralized =='
foreach ($S in $SEEDS) {
    $OUT = Join-Path $LOG_DIR "transe_full_reference_seed${S}.json"
    if ((-not $QUICK) -and (Test-Path $OUT) -and ((Get-Item $OUT).Length -gt 0)) {
        Write-Host "[skip] $OUT 已存在"
    } else {
        Invoke-Fkgb @('train', '--data-dir', $DATA_DIR, '--train-file', (Join-Path $DATA_DIR 'train.txt'),
            '--epochs', "$EPOCHS", '--seed', $S, '--out', $OUT)
    }
}

# 5) FedE：每个 N、每个 seed
Write-Host '== 5/5 FedE =='
foreach ($N in $CLIENTS) {
    foreach ($S in $SEEDS) {
        $OUT = Join-Path $LOG_DIR "fede_rel_r${N}_${FEDE_TAG}_seed${S}.json"
        if ((-not $QUICK) -and (Test-Path $OUT) -and ((Get-Item $OUT).Length -gt 0)) {
            Write-Host "[skip] $OUT 已存在"
        } else {
            Invoke-Fkgb @('federated', '--data-dir', $DATA_DIR,
                '--split-file', (Join-Path $SPLIT_DIR "rel_r${N}_seed${S}\split.json"),
                '--rounds', "$ROUNDS", '--local-epochs', "$LOCAL_EPOCHS", '--seed', $S, '--out', $OUT)
        }
    }
}

# 6) 汇总
Write-Host '== 汇总 =='
Invoke-Run (@($PYTHON, (Join-Path $ROOT 'scripts\summarize.py'),
    '--log-dir', $LOG_DIR, '--split-dir', $SPLIT_DIR,
    '--seeds') + $SEEDS + @('--clients') + $CLIENTS + @('--fede-tag', $FEDE_TAG))

Write-Host "[done] 结果日志：$LOG_DIR"
