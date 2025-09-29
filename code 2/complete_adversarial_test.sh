#!/bin/bash
# 正确的雨雾和遮挡测试脚本
# 使用相同的问题集合，但对不同版本的视频分别进行视觉理解和推理

WORK_DIR="/root/autodl-tmp/sida/vsi_adversarial_experiment"
EMBODIEDR_DIR="$WORK_DIR/Embodied-R.code"
MODEL_7B="/root/autodl-tmp/sida/model/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/eed13092ef92e448dd6875b2a00151bd3f7db0ac"
MODEL_3B="/root/autodl-tmp/sida/model/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"

# 使用标准的标注文件作为问题集合
ANNOTATION_FILE="$WORK_DIR/annotations/test_data.json"

echo "开始完整的VSI-Bench对抗性测试（雨雾+遮挡）..."
echo "使用问题集合: $ANNOTATION_FILE"

# 创建结果目录
mkdir -p "$WORK_DIR/results/rain_fog"
mkdir -p "$WORK_DIR/results/occlusion"

# 指定要处理的视频基础ID（不包含后缀）
TARGET_VIDEO_IDS="41069025 41069043 41069048 41125700 41125731 41125760 41142280 41159504 41159525 41159530"

# 函数：过滤标注文件，只保留指定视频的问题
filter_annotations() {
    local video_folder=$1
    local output_file=$2
    local test_type=$3
    
    echo "过滤标注文件，只保留指定的10个视频的问题..."
    python3 -c "
import json
import os

# 指定的目标视频ID列表（不包含扩展名和后缀）
target_video_ids = ['41069025', '41069043', '41069048', '41125700', 
                    '41125731', '41125760', '41142280', '41159504', 
                    '41159525', '41159530']

# 读取原始标注
with open('$ANNOTATION_FILE', 'r') as f:
    annotations = json.load(f)

print(f'原始标注文件包含 {len(annotations)} 个问题')

# 检查视频文件夹中实际存在哪些目标视频，并建立ID到实际文件名的映射
video_folder = '$video_folder'
test_type = '$test_type'
id_to_filename_map = {}  # 从视频ID映射到实际文件名

print(f'检查视频文件夹: {video_folder}')
print(f'测试类型: {test_type}')

if os.path.exists(video_folder):
    folder_videos = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
    print(f'视频文件夹中找到 {len(folder_videos)} 个视频文件')
    print('前5个视频文件示例:', folder_videos[:5])
    
    # 检查每个目标视频ID是否有对应的文件
    for video_id in target_video_ids:
        # 可能的文件名模式
        possible_names = [
            f'{video_id}.mp4',                    # 原始格式
            f'{video_id}_{test_type}.mp4',        # 带测试类型后缀
            f'{video_id}_rain_fog.mp4',           # rain_fog后缀
            f'{video_id}_occlusion.mp4'           # occlusion后缀
        ]
        
        found_filename = None
        for possible_name in possible_names:
            if possible_name in folder_videos:
                found_filename = possible_name
                id_to_filename_map[video_id] = found_filename
                print(f'  找到匹配文件: {video_id} -> {found_filename}')
                break
        
        if not found_filename:
            print(f'  未找到匹配文件: {video_id}')
else:
    print(f'警告: 视频文件夹 {video_folder} 不存在')

print(f'目标视频中存在的: {len(id_to_filename_map)} 个')
print('存在的视频ID:', list(id_to_filename_map.keys()))

# 过滤标注，只保留存在的目标视频的问题，并更新video_id为实际文件名
filtered_annotations = []
for ann in annotations:
    original_video_id = ann.get('video_id', '')
    # 从video_id中提取基础ID（去掉.mp4）
    base_id = original_video_id.replace('.mp4', '') if original_video_id.endswith('.mp4') else original_video_id
    
    if base_id in id_to_filename_map:
        # 创建新的标注记录，更新video_id为实际文件名
        new_ann = ann.copy()
        new_ann['video_id'] = id_to_filename_map[base_id]  # 更新为实际文件名
        new_ann['original_video_id'] = original_video_id   # 保留原始video_id用于调试
        filtered_annotations.append(new_ann)

print(f'过滤后保留 {len(filtered_annotations)} 个问题（来自 {len(id_to_filename_map)} 个视频）')

# 统计每个视频的问题数量（使用原始video_id统计，便于理解）
video_question_count = {}
for ann in filtered_annotations:
    original_video_id = ann.get('original_video_id', ann.get('video_id', ''))
    video_question_count[original_video_id] = video_question_count.get(original_video_id, 0) + 1

print('每个视频的问题数量:')
for video, count in sorted(video_question_count.items()):
    print(f'  {video}: {count} 个问题')

# 显示实际的文件名映射
print('\\n视频ID到实际文件名的映射:')
for base_id, actual_filename in sorted(id_to_filename_map.items()):
    print(f'  {base_id}.mp4 -> {actual_filename}')

# 保存过滤后的标注
with open('$output_file', 'w') as f:
    json.dump(filtered_annotations, f, indent=2)

print(f'\\n过滤后的标注保存到: $output_file')
print(f'标注文件中的video_id已更新为实际文件名')
"
}

# 函数：运行单个测试
run_test() {
    local test_type=$1
    local video_folder=$2
    local result_folder=$3
    
    echo ""
    echo "=== 开始${test_type}测试 ==="
    echo "视频目录: $video_folder"
    echo "结果目录: $result_folder"
    
    # 检查视频目录是否存在且有内容
    if [ ! -d "$video_folder" ] || [ -z "$(ls -A "$video_folder" 2>/dev/null)" ]; then
        echo "警告: ${test_type}视频目录不存在或为空，跳过测试"
        return 1
    fi
    
    # 统计视频数量
    video_count=$(ls "$video_folder"/*.mp4 2>/dev/null | wc -l)
    echo "找到 $video_count 个视频文件"
    
    if [ $video_count -eq 0 ]; then
        echo "警告: ${test_type}目录中没有找到视频文件，跳过测试"
        return 1
    fi
    
    # 显示前几个视频文件
    echo "视频文件示例:"
    ls "$video_folder"/*.mp4 | head -3
    
    # 过滤标注文件，生成当前测试专用的问题集合
    local filtered_annotation="$result_folder/filtered_test_data.json"
    filter_annotations "$video_folder" "$filtered_annotation" "$test_type"
    
    if [ ! -f "$filtered_annotation" ]; then
        echo "错误: 无法创建过滤后的标注文件"
        return 1
    fi
    
    # 验证过滤结果
    question_count=$(python3 -c "
import json
try:
    with open('$filtered_annotation', 'r') as f:
        data = json.load(f)
    print(len(data))
except:
    print(0)
")
    
    if [ "$question_count" = "0" ]; then
        echo "错误: 过滤后没有有效问题"
        return 1
    fi
    
    echo "将处理 $question_count 个问题"
    
    cd "$EMBODIEDR_DIR"
    
    # 第一阶段：视觉理解
    echo "--- 阶段1: 视觉理解 ---"
    python train/conver_format/VLM_perception_local.py \
      --model_path "$MODEL_7B" \
      --data_paths "$filtered_annotation" \
      --folder_path "$video_folder" \
      --save_path "$result_folder"
    
    if [ $? -ne 0 ]; then
        echo "错误: ${test_type}视觉处理失败"
        return 1
    fi
    
    # 检查并重命名生成的文件
    echo "--- 检查生成的文件 ---"
    ls -la "$result_folder/"
    
    # 找到实际生成的文件
    generated_file=""
    if [ -f "$result_folder/test_data.json" ]; then
        generated_file="$result_folder/test_data.json"
        echo "找到标准文件: test_data.json"
    else
        # 寻找其他可能的文件并重命名
        for pattern in "processed_*.json" "*.json"; do
            for file in "$result_folder"/$pattern; do
                if [ -f "$file" ] && [ "$(basename "$file")" != "filtered_test_data.json" ]; then
                    echo "找到文件: $file"
                    mv "$file" "$result_folder/test_data.json"
                    generated_file="$result_folder/test_data.json"
                    echo "已重命名为: test_data.json"
                    break 2
                fi
            done
        done
    fi
    
    if [ -z "$generated_file" ] || [ ! -f "$result_folder/test_data.json" ]; then
        echo "错误: ${test_type}视觉处理没有生成预期的结果文件"
        echo "目录内容:"
        ls -la "$result_folder/"
        return 1
    fi
    
    # 验证生成的视觉理解文件
    processed_count=$(python3 -c "
import json
try:
    with open('$result_folder/test_data.json', 'r') as f:
        data = json.load(f)
    print(len(data))
except Exception as e:
    print(0)
    print('Error:', str(e), file=__import__('sys').stderr)
" 2>/dev/null)
    
    echo "视觉理解处理的问题数量: $processed_count"
    
    if [ "$processed_count" = "0" ]; then
        echo "错误: ${test_type}生成的视觉理解文件为空或格式错误"
        return 1
    fi
    
    # 第二阶段：推理
    echo "--- 阶段2: 推理 ---"
    cd infer
    
    python batch_inference.py \
      --model "$MODEL_3B" \
      --input_file "$result_folder/test_data.json" \
      --output_file "$WORK_DIR/results/${test_type}_results.json" \
      --batch_size 1 \
      --max_tokens 3096
    
    local inference_result=$?
    cd ..
    
    if [ $inference_result -ne 0 ]; then
        echo "错误: ${test_type}推理失败"
        return 1
    fi
    
    # 验证最终结果
    if [ -f "$WORK_DIR/results/${test_type}_results.json" ]; then
        result_count=$(python3 -c "
import json
try:
    with open('$WORK_DIR/results/${test_type}_results.json', 'r') as f:
        data = json.load(f)
    print(len(data))
except:
    print(0)
" 2>/dev/null)
        echo "✅ ${test_type}测试完成，生成 $result_count 个结果"
        return 0
    else
        echo "❌ ${test_type}测试失败，未生成结果文件"
        return 1
    fi
}

# 主程序开始
echo "检查必要文件和目录..."

# 检查标注文件是否存在
if [ ! -f "$ANNOTATION_FILE" ]; then
    echo "错误: 找不到标注文件 $ANNOTATION_FILE"
    exit 1
fi

# 显示标注文件信息
total_questions=$(python3 -c "
import json
with open('$ANNOTATION_FILE', 'r') as f:
    data = json.load(f)
print(len(data))
")
echo "标注文件包含 $total_questions 个问题"

# 检查视频目录并显示可用视频
echo ""
echo "检查视频目录："
echo "- 雨雾视频目录: $WORK_DIR/rain_fog"
if [ -d "$WORK_DIR/rain_fog" ]; then
    rain_fog_count=$(ls "$WORK_DIR/rain_fog"/*.mp4 2>/dev/null | wc -l)
    echo "  找到 $rain_fog_count 个雨雾视频文件"
    ls "$WORK_DIR/rain_fog"/*.mp4 2>/dev/null | head -3
else
    echo "  目录不存在"
fi

echo "- 遮挡视频目录: $WORK_DIR/occlusion"  
if [ -d "$WORK_DIR/occlusion" ]; then
    occlusion_count=$(ls "$WORK_DIR/occlusion"/*.mp4 2>/dev/null | wc -l)
    echo "  找到 $occlusion_count 个遮挡视频文件"
    ls "$WORK_DIR/occlusion"/*.mp4 2>/dev/null | head -3
else
    echo "  目录不存在"
fi

echo ""
echo "开始对抗性测试..."

# 运行雨雾测试
if run_test "rain_fog" "$WORK_DIR/rain_fog" "$WORK_DIR/results/rain_fog"; then
    echo "✅ 雨雾测试成功完成"
    rain_fog_success=true
else
    echo "❌ 雨雾测试失败"
    rain_fog_success=false
fi

echo ""

# 运行遮挡测试
if run_test "occlusion" "$WORK_DIR/occlusion" "$WORK_DIR/results/occlusion"; then
    echo "✅ 遮挡测试成功完成"
    occlusion_success=true
else
    echo "❌ 遮挡测试失败"
    occlusion_success=false
fi

echo ""
echo "=== 测试完成总结 ==="
echo "结果文件："

for result_type in "original" "rain_fog" "occlusion"; do
    result_file="$WORK_DIR/results/${result_type}_results.json"
    if [ -f "$result_file" ]; then
        count=$(python3 -c "
import json
try:
    with open('$result_file', 'r') as f:
        data = json.load(f)
    print(len(data))
except:
    print(0)
" 2>/dev/null)
        echo "  - ${result_type}: $count 个结果 ✅"
    else
        echo "  - ${result_type}: 文件不存在 ❌"
    fi
done

echo ""
if [ -f "$WORK_DIR/results/original_results.json" ] && 
   [ -f "$WORK_DIR/results/rain_fog_results.json" ] && 
   [ -f "$WORK_DIR/results/occlusion_results.json" ]; then
    echo "🎉 所有测试完成！现在可以运行结果分析脚本来比较三种条件下的性能差异"
    echo ""
    echo "建议下一步："
    echo "1. 创建结果分析脚本"
    echo "2. 比较original vs rain_fog vs occlusion的性能"
    echo "3. 分析模型在不同视觉干扰下的鲁棒性"
else
    echo "⚠️  部分测试未完成，请检查日志中的错误信息"
fi