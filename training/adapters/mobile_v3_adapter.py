"""
Adapter for Mobile-Agent-v3 (mobile_v3/run_mobileagentv3.py)
连接训练系统和实际的 Mobile-Agent-v3 执行流程
"""

import sys
import os
import json
import time
import uuid
import re
from datetime import datetime
from PIL import Image
from typing import Dict, Any, List, Optional

# Add mobile_v3 to path
mobile_v3_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'mobile_v3')
if mobile_v3_path not in sys.path:
    sys.path.insert(0, mobile_v3_path)

from utils.mobile_agent_e import (
    InfoPool, 
    Manager, 
    Executor, 
    Notetaker, 
    ActionReflector,
    INPUT_KNOW
)
from utils.call_mobile_agent_e import GUIOwlWrapper


class MobileV3Adapter:
    """
    适配器：将 mobile_v3 的 Mobile-Agent-v3 集成到训练系统中
    
    这个适配器实现了训练系统需要的接口，内部使用 mobile_v3 的实际组件
    """
    
    def __init__(
        self,
        controller,  # AndroidController 实例
        vllm_wrapper = None,  # 模型包装器（LocalModelWrapper 或 GUIOwlWrapper）
        api_key: str = None,
        base_url: str = None,
        model: str = None,
        log_path: str = "./logs",
        coor_type: str = "abs",
        if_notetaker: bool = False,
        additional_knowledge: str = ""
    ):
        """
        初始化 Mobile-Agent-v3 适配器
        
        Args:
            controller: AndroidController 或 HarmonyOSController 实例
            vllm_wrapper: 模型包装器（LocalModelWrapper 或 GUIOwlWrapper）
                         如果提供，则使用此包装器；否则根据 api_key 创建 GUIOwlWrapper
            api_key: API 密钥（当不使用 vllm_wrapper 时）
            base_url: API 基础 URL（当不使用 vllm_wrapper 时）
            model: 模型名称（当不使用 vllm_wrapper 时）
            log_path: 日志保存路径
            coor_type: 坐标类型 ('abs' 或相对坐标)
            if_notetaker: 是否使用 Notetaker
            additional_knowledge: 额外知识
        """
        self.controller = controller
        self.log_path = log_path
        self.coor_type = coor_type
        self.if_notetaker = if_notetaker
        self.additional_knowledge = additional_knowledge
        
        # 初始化 Mobile-Agent-v3 组件
        if vllm_wrapper is not None:
            # 使用提供的包装器（支持本地模型或 API）
            self.vllm = vllm_wrapper
        elif api_key and base_url and model:
            # 创建 API 包装器
            self.vllm = GUIOwlWrapper(api_key, base_url, model)
        else:
            raise ValueError("必须提供 vllm_wrapper 或 (api_key, base_url, model)")
        self.manager = Manager()
        self.executor = Executor()
        self.notetaker = Notetaker()
        self.action_reflector = ActionReflector()
        
        # 创建日志目录
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    def reset(self, instruction: str, save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        重置环境，开始新任务
        
        Args:
            instruction: 任务指令
            save_path: 保存路径（可选）
            
        Returns:
            初始状态
        """
        # 创建保存路径
        if save_path is None:
            now = datetime.now()
            time_str = now.strftime("%Y%m%d_%H%M%S")
            # 清理任务名称,移除特殊字符和空格
            safe_instruction = "".join(c for c in instruction[:20] if c.isalnum() or c in (' ', '-', '_'))
            safe_instruction = safe_instruction.replace(' ', '_').strip('_')[:20]
            save_path = os.path.join(self.log_path, f"{time_str}_{safe_instruction}")
        
        self.save_path = save_path
        # 递归创建目录
        os.makedirs(save_path, exist_ok=True)
        
        self.image_save_path = os.path.join(save_path, "images")
        os.makedirs(self.image_save_path, exist_ok=True)
        
        # 初始化 InfoPool
        self.info_pool = InfoPool(
            additional_knowledge_manager=self.additional_knowledge,
            additional_knowledge_executor=INPUT_KNOW,
            err_to_manager_thresh=2
        )
        self.info_pool.instruction = instruction
        
        # 重置步数
        self.current_step = 0
        
        # 获取初始截图
        current_time = datetime.now()
        formatted_time = current_time.strftime(f'%Y-%m-%d-{current_time.hour * 3600 + current_time.minute * 60 + current_time.second}-{str(uuid.uuid4().hex[:8])}')
        self.current_screenshot_path = os.path.join(self.image_save_path, f"screenshot_{formatted_time}.png")
        
        for _ in range(5):
            if not self.controller.get_screenshot(self.current_screenshot_path):
                print("Get screenshot failed, retry.")
                time.sleep(5)
            else:
                break
        
        # 返回初始状态
        width, height = Image.open(self.current_screenshot_path).size
        
        return {
            'screenshot': self.current_screenshot_path,
            'width': width,
            'height': height,
            'step': self.current_step,
            'instruction': instruction
        }
    
    def step(self, instruction: str, state: Optional[Dict] = None, return_log_probs: bool = False) -> Dict[str, Any]:
        """
        执行一步 Mobile-Agent-v3
        
        这是训练系统调用的主要接口
        
        Args:
            instruction: 任务指令
            state: 当前状态（可选）
            return_log_probs: 是否返回 log_probs（用于训练）
            
        Returns:
            包含 action, observation, log_prob 等信息的字典
        """
        if self.current_step == 0 and state is None:
            # 首次调用，需要 reset
            state = self.reset(instruction)
        
        # 如果 state 只有 screenshot，从图片获取宽高
        if 'width' not in state or 'height' not in state:
            if 'screenshot' in state:
                img = Image.open(state['screenshot'])
                width, height = img.size
                state['width'] = width
                state['height'] = height
            else:
                # 使用当前截图
                img = Image.open(self.current_screenshot_path)
                width, height = img.size
        else:
            width, height = state['width'], state['height']
        
        local_image_dir = self.current_screenshot_path
        
        # 创建步骤保存目录
        message_save_path = os.path.join(self.save_path, f"step_{self.current_step + 1}")
        os.makedirs(message_save_path, exist_ok=True)
        
        # ============================================
        # Phase 1: Manager (规划)
        # ============================================
        
        self.info_pool.error_flag_plan = False
        err_to_manager_thresh = self.info_pool.err_to_manager_thresh
        
        if len(self.info_pool.action_outcomes) >= err_to_manager_thresh:
            latest_outcomes = self.info_pool.action_outcomes[-err_to_manager_thresh:]
            count = sum(1 for outcome in latest_outcomes if outcome in ["B", "C"])
            if count == err_to_manager_thresh:
                self.info_pool.error_flag_plan = True
        
        skip_manager = False
        if not self.info_pool.error_flag_plan and len(self.info_pool.action_history) > 0:
            if self.info_pool.action_history[-1]['action'] == 'invalid':
                skip_manager = True
        
        if not skip_manager:
            print("\n### Manager (规划) ... ###\n")
            prompt_planning = self.manager.get_prompt(self.info_pool)
            output_planning, message_manager, raw_response, manager_log_prob = self.vllm.predict_mm(
                prompt_planning,
                [local_image_dir],
                return_log_probs=return_log_probs
            )
            
            # 保存 Manager 消息
            message_file = os.path.join(message_save_path, "manager.json")
            message_data = {
                "name": "manager",
                "messages": message_manager,
                "response": output_planning,
                "step_id": self.current_step + 1
            }
            with open(message_file, 'w', encoding='utf-8') as f:
                json.dump(message_data, f, ensure_ascii=False, indent=4)
            
            parsed_result_planning = self.manager.parse_response(output_planning)
            self.info_pool.completed_plan = parsed_result_planning['completed_subgoal']
            self.info_pool.plan = parsed_result_planning['plan']
            
            print(f'Completed subgoal: {self.info_pool.completed_plan}')
            print(f'Planning thought: {parsed_result_planning["thought"]}')
            print(f'Plan: {self.info_pool.plan}\n')
            
            # 检查是否完成
            if "Finished" in self.info_pool.plan.strip() and len(self.info_pool.plan.strip()) < 15:
                print("任务完成！")
                return {
                    'action': {'action': 'finished'},
                    'observation': '任务已完成',
                    'done': True,
                    'success': True,
                    'log_prob': None,
                    'manager_output': output_planning,
                    'plan': self.info_pool.plan
                }
        
        # ============================================
        # Phase 2: Executor (执行)
        # ============================================
        
        print("\n### Executor (执行) ... ###\n")
        
        prompt_action = self.executor.get_prompt(self.info_pool)
        
        output_action, message_operator, raw_response, executor_log_prob = self.vllm.predict_mm(
            prompt_action,
            [local_image_dir],
            return_log_probs=return_log_probs
        )
        
        if not raw_response:
            raise RuntimeError('Error calling LLM in operator phase.')
        
        parsed_result_action = self.executor.parse_response(output_action)
        action_thought = parsed_result_action['thought']
        action_object_str = parsed_result_action['action']
        action_description = parsed_result_action['description']
        
        self.info_pool.last_action_thought = action_thought
        self.info_pool.last_summary = action_description if action_description else "执行动作"
        
        # ============================================================
        # 严格的格式检查 (参考 run_mobileagentv3.py)
        # 如果模型输出不符合格式,立即返回 invalid 动作并给予很差的奖励(-0.5)
        # 这样可以让模型在训练早期就学会正确的输出格式
        # ============================================================
        if (not action_thought) or (not action_object_str):
            print('❌ 动作输出格式不正确: thought 或 action 为空')
            self.info_pool.last_action = {"action": "invalid"}
            self.info_pool.action_history.append({"action": "invalid"})
            self.info_pool.summary_history.append(action_description if action_description else "格式错误")
            self.info_pool.action_outcomes.append("C")
            self.info_pool.error_descriptions.append("invalid action format, do nothing.")
            
            return {
                'action': {'action': 'invalid'},
                'observation': 'Invalid action format - missing thought or action',
                'done': False,
                'success': False,
                'reward': -0.5,  # 给予很差的奖励
                'action_outcome': 'invalid',  # 标记为 invalid,方便识别
                'log_prob': executor_log_prob
            }
        
        action_object_str = action_object_str.replace("```", "").replace("json", "").strip()
        print(f'Thought: {action_thought}')
        print(f'Action: {action_object_str}')
        print(f'Description: {action_description}')
        
        # 参考 run_mobileagentv3.py: 严格的 JSON 解析,失败立即返回 invalid
        try:
            action_object = json.loads(action_object_str)
        except json.JSONDecodeError as e:
            print(f'❌ JSON 解析失败: {e}')
            self.info_pool.last_action = {"action": "invalid"}
            self.info_pool.action_history.append({"action": "invalid"})
            self.info_pool.summary_history.append(action_description)
            self.info_pool.action_outcomes.append("C")
            self.info_pool.error_descriptions.append("invalid action format, do nothing.")
            
            return {
                'action': {'action': 'invalid'},
                'observation': f'JSON parse error: {str(e)}',
                'done': False,
                'success': False,
                'reward': -0.5,
                'action_outcome': 'invalid',  # 标记为 invalid,方便识别
                'log_prob': executor_log_prob
            }
        
        # 保存 Executor 消息
        operator_response = f'''### Thought ###
{action_thought}

### Action ###
{action_object}

### Description ###
{action_description}'''
        
        message_file = os.path.join(message_save_path, "operator.json")
        message_data = {
            "name": "operator",
            "messages": message_operator,
            "response": operator_response,
            "step_id": self.current_step + 1
        }
        with open(message_file, 'w', encoding='utf-8') as f:
            json.dump(message_data, f, ensure_ascii=False, indent=4)
        
        # 处理 answer 动作
        if action_object['action'] == "answer":
            answer_content = action_object['text']
            print(f"任务完成，答案: {answer_content}")
            return {
                'action': action_object,
                'observation': f'Answer: {answer_content}',
                'done': True,
                'success': True,
                'log_prob': executor_log_prob,
                'answer': answer_content
            }
        
        # 坐标转换
        if self.coor_type != "abs":
            if "coordinate" in action_object:
                action_object['coordinate'] = [
                    int(action_object['coordinate'][0] / 1000 * width),
                    int(action_object['coordinate'][1] / 1000 * height)
                ]
            if "coordinate2" in action_object:
                action_object['coordinate2'] = [
                    int(action_object['coordinate2'][0] / 1000 * width),
                    int(action_object['coordinate2'][1] / 1000 * height)
                ]
        
        # 执行动作 - 任何异常都视为 invalid
        try:
            if action_object['action'] == "click":
                self.controller.tap(action_object['coordinate'][0], action_object['coordinate'][1])
            elif action_object['action'] == "swipe":
                self.controller.slide(
                    action_object['coordinate'][0],
                    action_object['coordinate'][1],
                    action_object['coordinate2'][0],
                    action_object['coordinate2'][1]
                )
            elif action_object['action'] == "type":
                self.controller.type(action_object['text'])
            elif action_object['action'] == "system_button":
                if action_object['button'] == "Back":
                    self.controller.back()
                elif action_object['button'] == "Home":
                    self.controller.home()
            
            self.info_pool.last_action = action_object
            
        except Exception as e:
            print(f'❌ 执行动作时出错: {e}')
            self.info_pool.last_action = {"action": "invalid"}
            self.info_pool.action_history.append({"action": "invalid"})
            self.info_pool.summary_history.append(action_description)
            self.info_pool.action_outcomes.append("C")
            self.info_pool.error_descriptions.append("invalid action format, do nothing.")
            
            return {
                'action': {'action': 'invalid'},
                'observation': f'Execution error: {str(e)}',
                'done': False,
                'success': False,
                'reward': -0.5,
                'action_outcome': 'invalid',  # 标记为 invalid,方便识别
                'log_prob': executor_log_prob
            }
        
        # 等待动作执行
        if self.current_step == 0:
            time.sleep(8)  # 首次打开应用可能有弹窗
        time.sleep(2)
        
        # 获取新截图
        current_time = datetime.now()
        formatted_time = current_time.strftime(f'%Y-%m-%d-{current_time.hour * 3600 + current_time.minute * 60 + current_time.second}-{str(uuid.uuid4().hex[:8])}')
        new_screenshot_path = os.path.join(self.image_save_path, f"screenshot_{formatted_time}.png")
        
        for _ in range(5):
            if not self.controller.get_screenshot(new_screenshot_path):
                print("Get screenshot failed, retry.")
                time.sleep(5)
            else:
                break
        
        # ============================================
        # Phase 3: Reflector (反思)
        # ============================================
        
        print("\n### Reflector (反思) ... ###\n")
        
        prompt_action_reflect = self.action_reflector.get_prompt(self.info_pool)
        output_action_reflect, message_reflector, raw_response, reflector_log_prob = self.vllm.predict_mm(
            prompt_action_reflect,
            [local_image_dir, new_screenshot_path],
            return_log_probs=return_log_probs
        )
        
        # 保存 Reflector 消息
        message_file = os.path.join(message_save_path, "reflector.json")
        message_data = {
            "name": "reflector",
            "messages": message_reflector,
            "response": output_action_reflect,
            "step_id": self.current_step + 1
        }
        with open(message_file, 'w', encoding='utf-8') as f:
            json.dump(message_data, f, ensure_ascii=False, indent=4)
        
        parsed_result_action_reflect = self.action_reflector.parse_response(output_action_reflect)
        outcome = parsed_result_action_reflect['outcome']
        error_description = parsed_result_action_reflect['error_description']
        
        if "A" in outcome:
            action_outcome = "A"  # 成功
        elif "B" in outcome:
            action_outcome = "B"  # 失败，进入错误页面
        elif "C" in outcome:
            action_outcome = "C"  # 失败，没有变化
        else:
            action_outcome = "C"
        
        print(f'Reflection outcome: {action_outcome}')
        print(f'Error description: {error_description}')
        print(f'Progress status: {self.info_pool.completed_plan}\n')
        
        # 更新历史
        self.info_pool.action_history.append(action_object)
        self.info_pool.summary_history.append(action_description)
        self.info_pool.action_outcomes.append(action_outcome)
        self.info_pool.error_descriptions.append(error_description)
        self.info_pool.progress_status = self.info_pool.completed_plan
        
        # ============================================
        # Phase 4: Notetaker (可选)
        # ============================================
        
        important_notes = ""
        if action_outcome == "A" and self.if_notetaker:
            print("\n### NoteKeeper (记录) ... ###\n")
            
            prompt_note = self.notetaker.get_prompt(self.info_pool)
            output_note, message_notekeeper, raw_response = self.vllm.predict_mm(
                prompt_note,
                [new_screenshot_path]
            )
            
            message_file = os.path.join(message_save_path, "notekeeper.json")
            message_data = {
                "name": "notekeeper",
                "messages": message_notekeeper,
                "response": output_note,
                "step_id": self.current_step + 1
            }
            with open(message_file, 'w', encoding='utf-8') as f:
                json.dump(message_data, f, ensure_ascii=False, indent=4)
            
            parsed_result_note = self.notetaker.parse_response(output_note)
            important_notes = parsed_result_note['important_notes']
            self.info_pool.important_notes = important_notes
            
            print(f'Important notes: {important_notes}\n')
        
        # 更新当前截图
        self.current_screenshot_path = new_screenshot_path
        self.current_step += 1
        
        # 获取新截图的宽高
        new_img = Image.open(new_screenshot_path)
        new_width, new_height = new_img.size
        
        # 计算立即奖励 (与 example_local_model_training.py 保持一致)
        immediate_reward = 0.0
        if action_outcome == "A":
            immediate_reward = 1.0  # 成功执行
        elif action_outcome == "B":
            immediate_reward = -0.5  # 导致错误页面
        elif action_outcome == "C":
            immediate_reward = -0.1  # 无变化
        # 注意: invalid 动作的奖励为 -0.5 (在上面的异常处理中返回)
        
        # 返回结果
        return {
            'action': action_object,
            'observation': action_description,
            'done': False,
            'success': action_outcome == "A",
            'reward': immediate_reward,
            'log_prob': None,  # TODO: 如果需要，可以从模型中提取 log_prob
            'action_outcome': action_outcome,
            'error_description': error_description,
            'important_notes': important_notes,
            'screenshot': new_screenshot_path,
            'width': new_width,
            'height': new_height,
            'manager_output': output_planning if not skip_manager else None,
            'executor_output': output_action,
            'reflector_output': output_action_reflect
        }
    
    def get_trainable_parameters(self):
        """
        获取可训练的参数
        
        注意：如果使用 API 模式（vLLM），这里返回空列表
        如果使用本地模型，需要返回模型的参数
        """
        # TODO: 如果使用本地模型进行训练，在这里返回模型参数
        return []

