"""
本地模型包装器 - 用于训练
支持本地加载模型并获取梯度
"""

import torch
import torch.nn as nn
from transformers import AutoModelForVision2Seq, AutoProcessor
from typing import List, Dict, Any, Optional
import PIL.Image


class LocalModelWrapper:
    """
    本地模型包装器
    
    与 GUIOwlWrapper (API模式) 不同，这个包装器：
    1. 本地加载模型
    2. 返回可训练的参数
    3. 支持梯度计算
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        torch_dtype: str = "float16"
    ):
        """
        初始化本地模型
        
        Args:
            model_path: 模型路径（本地目录）
            device: 设备
            load_in_8bit: 是否使用 8bit 量化
            load_in_4bit: 是否使用 4bit 量化
            torch_dtype: 数据类型
        """
        self.model_path = model_path
        self.device = device
        
        print(f"加载本地模型: {model_path}")
        
        # 转换 torch_dtype
        if torch_dtype == "float16":
            dtype = torch.float16
        elif torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        # 加载模型
        if load_in_8bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True
            )
        elif load_in_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype
            )
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map=device,
                trust_remote_code=True
            )
        
        # 设置为训练模式（重要！）
        self.model.train()
        
        print(f"✓ 模型加载完成")
        print(f"  - 参数量: {sum(p.numel() for p in self.model.parameters()) / 1e9:.2f}B")
        print(f"  - 可训练参数: {sum(p.numel() for p in self.model.parameters() if p.requires_grad) / 1e9:.2f}B")
    
    def predict_mm(
        self,
        prompt: str,
        image_paths: List[str],
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        return_log_probs: bool = False
    ) -> tuple:
        """
        多模态预测
        
        Args:
            prompt: 文本提示
            image_paths: 图片路径列表
            max_new_tokens: 最大生成长度
            temperature: 温度参数
            return_log_probs: 是否返回 log_probs
            
        Returns:
            (response_text, messages, success, log_probs)
        """
        try:
            # 加载图片
            images = [PIL.Image.open(img_path).convert('RGB') for img_path in image_paths]
            
            # 构造消息
            if len(images) == 1:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt}
                        ]
                    }
                ]
            else:
                # 多张图片
                content = []
                for _ in images:
                    content.append({"type": "image"})
                content.append({"type": "text", "text": prompt})
                messages = [{"role": "user", "content": content}]
            
            # 应用聊天模板
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # 处理输入
            inputs = self.processor(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=True
            ).to(self.model.device)
            
            # 生成
            with torch.set_grad_enabled(return_log_probs):  # 如果需要 log_probs，保留梯度
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                    return_dict_in_generate=return_log_probs,
                    output_scores=return_log_probs
                )
            
            # 解码输出
            if return_log_probs:
                generated_ids = outputs.sequences
            else:
                generated_ids = outputs
            
            # 只取新生成的 tokens
            generated_ids = generated_ids[:, inputs['input_ids'].shape[1]:]
            response_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
            
            # 计算 log_probs（如果需要）
            log_probs = None
            if return_log_probs and hasattr(outputs, 'scores'):
                # outputs.scores 是一个 tuple，每个元素是 (batch_size, vocab_size)
                # 我们需要计算实际生成的 tokens 的 log_prob
                log_probs_list = []
                for step_idx, score in enumerate(outputs.scores):
                    # score: (batch_size, vocab_size)
                    log_prob = torch.log_softmax(score, dim=-1)
                    # 获取实际生成的 token
                    if step_idx < generated_ids.shape[1]:
                        token_id = generated_ids[0, step_idx]
                        token_log_prob = log_prob[0, token_id]
                        log_probs_list.append(token_log_prob)
                
                if log_probs_list:
                    log_probs = torch.stack(log_probs_list).mean()  # 平均 log_prob
            
            return response_text, messages, True, log_probs
        
        except Exception as e:
            print(f"模型预测出错: {e}")
            import traceback
            traceback.print_exc()
            return "", [], False, None
    
    def get_parameters(self) -> List[torch.nn.Parameter]:
        """
        获取模型的可训练参数
        
        这是训练系统需要的核心方法
        """
        return [p for p in self.model.parameters() if p.requires_grad]
    
    def train_mode(self):
        """设置为训练模式"""
        self.model.train()
    
    def eval_mode(self):
        """设置为评估模式"""
        self.model.eval()

