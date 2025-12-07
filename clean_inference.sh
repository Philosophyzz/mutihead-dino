#!/bin/bash
set -euo pipefail

# 清除推理生成的文件
# 运行 run_inference.sh 会在 outputs/fewshot_inference 下生成：
# - inference_results.json
# - meta_result.json
# - masks/ 目录（包含所有预测的mask图片）
# - evaluation_metrics.json（如果运行了评估）

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/outputs/fewshot_inference"

echo "=" | tr '=' '=' | head -c 60; echo
echo "清除推理输出文件"
echo "=" | tr '=' '=' | head -c 60; echo

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "输出目录不存在: $OUTPUT_DIR"
    echo "无需清理。"
    exit 0
fi

echo "输出目录: $OUTPUT_DIR"
echo

# 列出将要删除的文件
echo "将要删除的文件和目录:"
echo

deleted_count=0

if [ -f "$OUTPUT_DIR/inference_results.json" ]; then
    echo "  - inference_results.json"
    deleted_count=$((deleted_count + 1))
fi

if [ -f "$OUTPUT_DIR/meta_result.json" ]; then
    echo "  - meta_result.json"
    deleted_count=$((deleted_count + 1))
fi

if [ -f "$OUTPUT_DIR/evaluation_metrics.json" ]; then
    echo "  - evaluation_metrics.json"
    deleted_count=$((deleted_count + 1))
fi

if [ -d "$OUTPUT_DIR/masks" ]; then
    mask_count=$(find "$OUTPUT_DIR/masks" -type f -name "*.png" 2>/dev/null | wc -l)
    echo "  - masks/ 目录 (包含 $mask_count 个mask文件)"
    deleted_count=$((deleted_count + 1))
fi

if [ $deleted_count -eq 0 ]; then
    echo "  (无文件需要删除)"
    exit 0
fi

echo
read -p "确认删除? [y/N] " -n 1 -r
echo

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消。"
    exit 0
fi

# 执行删除
echo
echo "删除中..."

if [ -f "$OUTPUT_DIR/inference_results.json" ]; then
    rm -f "$OUTPUT_DIR/inference_results.json"
    echo "  ✓ 已删除 inference_results.json"
fi

if [ -f "$OUTPUT_DIR/meta_result.json" ]; then
    rm -f "$OUTPUT_DIR/meta_result.json"
    echo "  ✓ 已删除 meta_result.json"
fi

if [ -f "$OUTPUT_DIR/evaluation_metrics.json" ]; then
    rm -f "$OUTPUT_DIR/evaluation_metrics.json"
    echo "  ✓ 已删除 evaluation_metrics.json"
fi

if [ -d "$OUTPUT_DIR/masks" ]; then
    rm -rf "$OUTPUT_DIR/masks"
    echo "  ✓ 已删除 masks/ 目录"
fi

echo
echo "=" | tr '=' '=' | head -c 60; echo
echo "✅ 清理完成！"
echo "=" | tr '=' '=' | head -c 60; echo
