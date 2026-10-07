# Frozen-model inference followed by fixed-weight assembly. No training.
$kitRoot = 'D:\AI+钢铁2\releases\steel2_20261001_22\MODEL_REPRODUCTION'
$freshRoot = Join-Path $PSScriptRoot 'verification_from_models'
& 'D:\python\python.exe' -X utf8 -B (Join-Path $kitRoot 'deploy_exploration.py') infer --kit $kitRoot --out $freshRoot
if ($LASTEXITCODE -ne 0) { throw 'Source inference failed' }
& 'D:\python\python.exe' -X utf8 -B (Join-Path $PSScriptRoot 'assemble_equal_blend.py') --bilinear-zip (Join-Path $freshRoot 'C063_Bilinear\求放过_bf_tap_predict_round2.zip') --attention-pc-zip (Join-Path $freshRoot 'C064_AttentionPC\求放过_bf_tap_predict_round2.zip') --output-dir (Join-Path $PSScriptRoot 'verification_blend_from_models')
if ($LASTEXITCODE -ne 0) { throw 'Equal assembly failed' }
