"""检查量化模型的可训练性"""
import sys
import os
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

MODEL_PATH = r"C:\Users\zhouyx\Desktop\MobileAgent-1\Mobile-Agent-v3\UI-TARS-2B-SFT"

print("测试 1: 无量化加载")
print("="*70)
try:
    model_normal = AutoModelForVision2Seq.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="cpu",  # 使用 CPU 避免显存问题
        trust_remote_code=True
    )
    
    total_params = sum(p.numel() for p in model_normal.parameters())
    trainable_params = sum(p.numel() for p in model_normal.parameters() if p.requires_grad)
    
    print(f"总参数: {total_params / 1e9:.2f}B")
    print(f"可训练参数: {trainable_params / 1e9:.2f}B")
    print(f"可训练比例: {trainable_params / total_params * 100:.2f}%")
    
    del model_normal
    torch.cuda.empty_cache()
except Exception as e:
    print(f"❌ 错误: {e}")

print("\n" + "="*70)
print("测试 2: 8bit 量化加载")
print("="*70)

if torch.cuda.is_available():
    try:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        model_8bit = AutoModelForVision2Seq.from_pretrained(
            MODEL_PATH,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        total_params = sum(p.numel() for p in model_8bit.parameters())
        trainable_params = sum(p.numel() for p in model_8bit.parameters() if p.requires_grad)
        
        print(f"总参数: {total_params / 1e9:.2f}B")
        print(f"可训练参数: {trainable_params / 1e9:.2f}B")
        print(f"可训练比例: {trainable_params / total_params * 100:.2f}%")
        
        print("\n⚠️  警告：量化后的模型通常需要使用 LoRA/QLoRA 才能训练！")
        
        del model_8bit
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"❌ 错误: {e}")
else:
    print("❌ 需要 CUDA 才能测试量化")

print("\n" + "="*70)
print("💡 建议：")
print("  1. 如果要训练量化模型，需要使用 PEFT (LoRA/QLoRA)")
print("  2. 或者不使用量化，直接加载 float16 模型")
print("="*70)
