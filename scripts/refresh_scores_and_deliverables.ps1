# 一键检查 V7/V8 云端状态、提交排行榜并自动刷新本地实验报告与答辩 PPT
Write-Host "=== 1. 检查 V7 / V8 云端 Notebook 状态 ===" -ForegroundColor Cyan
foreach ($k in @(
    "jiat220/ntl-v7-pack-glmvote",
    "jiat220/ntl-v8-pack-curlyfree-glmvote"
)) {
    $st = kaggle kernels status $k
    Write-Host "  $st"
}

Write-Host "`n=== 2. 查看当前全部线上提交记录与 Submission ID ===" -ForegroundColor Cyan
kaggle competitions submissions -c name-that-llm

Write-Host "`n=== 3. 当 V7 / V8 状态为 COMPLETE 后，可运行以下两行提交排行榜（今日剩余 2 次额度）===" -ForegroundColor Yellow
Write-Host '  kaggle competitions submit name-that-llm -k jiat220/ntl-v7-pack-glmvote -f submission.parquet -v 1 -m "V7 SOTA #1-0.730 Base + --pack (0-Corruption +42% Speedup) + 54-Feat GLM Vote"'
Write-Host '  kaggle competitions submit name-that-llm -k jiat220/ntl-v8-pack-curlyfree-glmvote -f submission.parquet -v 1 -m "V8 SOTA V7 + Forensic EDA Curly-Free GLM Queue"'

Write-Host "`n=== 4. 自动抓取最新 Submission ID & Public LB 并刷新本地实验报告与答辩 PPT ===" -ForegroundColor Green
python D:\kaggle_name_that_llm\src\06_generate_report_docx.py
python D:\kaggle_name_that_llm\src\07_generate_defense_pptx.py
Write-Host "`n已刷新至 D:\kaggle_name_that_llm\deliverables\" -ForegroundColor Green
