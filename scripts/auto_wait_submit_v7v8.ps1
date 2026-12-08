# 自动等待 V7 / V8 的 Kaggle GPU 冒烟 Commit 变为 COMPLETE，并立即自动提交排行榜
$targets = @(
    @{
        slug = "jiat220/ntl-v7-pack-glmvote"
        msg  = "V7 SOTA #1-0.730 Base + --pack (0-Corruption +42% Speedup) + 54-Feat GLM Vote"
        done = $false
    },
    @{
        slug = "jiat220/ntl-v8-pack-curlyfree-glmvote"
        msg  = "V8 SOTA V7 + Forensic EDA Curly-Free GLM Queue"
        done = $false
    }
)

Write-Host "开始监听 V7 / V8 云端 Commit 状态（每 60 秒检查一次，就绪后自动提交排行榜）..." -ForegroundColor Cyan

while ($true) {
    $allDone = $true
    $ts = Get-Date -Format "HH:mm:ss"
    foreach ($t in $targets) {
        if ($t.done) { continue }
        $st = (kaggle kernels status $t.slug 2>&1) -join " "
        Write-Host "[$ts] $st"
        if ($st -match "KernelWorkerStatus\.COMPLETE") {
            Write-Host ">>> [$ts] $($t.slug) 已 COMPLETE，正在自动提交排行榜..." -ForegroundColor Green
            kaggle competitions submit name-that-llm -k $t.slug -f submission.parquet -v 1 -m $t.msg
            if ($LASTEXITCODE -eq 0) {
                $t.done = $true
                Write-Host ">>> [$ts] $($t.slug) 提交成功！" -ForegroundColor Green
            } else {
                Write-Host ">>> [$ts] $($t.slug) 提交返回非 0，将在下轮重试。" -ForegroundColor Yellow
                $allDone = $false
            }
        } elseif ($st -match "KernelWorkerStatus\.(ERROR|CANCEL)") {
            Write-Host ">>> [$ts] $($t.slug) 内核运行失败或被取消，请检查 Kaggle 网页日志！" -ForegroundColor Red
            $t.done = $true
        } else {
            if ($st -notmatch "KernelWorkerStatus\.") {
                Write-Host ">>> [$ts] 临时网络超时/波动（非内核报错），将在 60 秒后自动重试..." -ForegroundColor Yellow
            }
            $allDone = $false
        }
    }
    if ($allDone) { break }
    Start-Sleep -Seconds 60
}

Write-Host "`n=== 当前全部线上提交记录 ===" -ForegroundColor Cyan
kaggle competitions submissions -c name-that-llm
