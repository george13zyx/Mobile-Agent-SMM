"""
诊断量化模型的可训练性
"""
import torch
from transformers import AutoModelForVision2Seq, BitsAndBytesConfig

MODEL_PATH = r"C:\Users\zhouyx\Desktop\MobileAgent-1\Mobile-Agent-v3\UI-TARS-2B-SFT"

print("="*70)
print("诊断：量化模型的参数状态")
print("="*70)

# 加载 8bit 量化模型
quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForVision2Seq.from_pretrained(
    MODEL_PATH,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True
)

print("\n1. 统计所有参数")
print("-" * 70)

total_params = 0
trainable_params = 0
frozen_params = 0

param_details = []

for name, param in model.named_parameters():
    total_params += param.numel()
    if param.requires_grad:
        trainable_params += param.numel()
        param_details.append((name, param.numel(), True))
    else:
        frozen_params += param.numel()
        if len(param_details) < 10:  # 只显示前10个冻结的
            param_details.append((name, param.numel(), False))

print(f"总参数: {total_params:,} ({total_params/1e9:.2f}B)")
print(f"可训练参数: {trainable_params:,} ({trainable_params/1e9:.2f}B)")
print(f"冻结参数: {frozen_params:,} ({frozen_params/1e9:.2f}B)")
print(f"可训练比例: {trainable_params/total_params*100:.2f}%")

print("\n2. 参数详情（前10个）")
print("-" * 70)
for name, size, trainable in param_details[:10]:
    status = "✓ 可训练" if trainable else "✗ 冻结"
    print(f"{status} | {name:50s} | {size:,}")

print("\n3. 按层类型统计")
print("-" * 70)

layer_types = {}
for name, param in model.named_parameters():
    # 提取层类型
    if 'embed' in name.lower():
        layer_type = 'embedding'
    elif 'vision' in name.lower() or 'visual' in name.lower():
        layer_type = 'vision_encoder'
    elif 'language_model' in name.lower() or 'lm' in name.lower():
        layer_type = 'language_model'
    elif 'lm_head' in name.lower() or 'output' in name.lower():
        layer_type = 'output_head'
    else:
        layer_type = 'other'
    
    if layer_type not in layer_types:
        layer_types[layer_type] = {'total': 0, 'trainable': 0}
    
    layer_types[layer_type]['total'] += param.numel()
    if param.requires_grad:
        layer_types[layer_type]['trainable'] += param.numel()

for layer_type, stats in sorted(layer_types.items()):
    total = stats['total']
    trainable = stats['trainable']
    ratio = trainable / total * 100 if total > 0 else 0
    print(f"{layer_type:20s} | 总: {total/1e9:.2f}B | 可训练: {trainable/1e9:.2f}B | 比例: {ratio:.1f}%")

print("\n" + "="*70)
print("💡 结论：")
if trainable_params < total_params * 0.5:
    print("  ⚠️  大部分参数被冻结！")
    print("  📌 8bit 量化通常会冻结主要权重")
    print("  📌 只有某些层（如 lm_head）可能可训练")
    print("\n  建议：")
    print("  1. 使用 LoRA/QLoRA 来训练量化模型")
    print("  2. 或者不使用量化，直接用 float16")
else:
    print("  ✓ 大部分参数可训练")
print("="*70)
