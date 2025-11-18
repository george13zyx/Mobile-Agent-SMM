"""
测试 invalid 动作立即终止任务的逻辑
"""

def simulate_training_step():
    """模拟训练步骤"""
    
    # 模拟任务列表
    tasks = [
        "Task 1: Open YouTube",
        "Task 2: Search for AI",
        "Task 3: Open Settings"
    ]
    
    # 模拟结果
    task_results = [
        # Task 1: 第一步就 invalid
        [
            {'action': {'action': 'invalid'}, 'reward': -0.5, 'action_outcome': 'invalid'},
        ],
        # Task 2: 连续两步 invalid
        [
            {'action': {'action': 'invalid'}, 'reward': -0.5, 'action_outcome': 'invalid'},
        ],
        # Task 3: 正常执行
        [
            {'action': {'action': 'click'}, 'reward': 1.0, 'action_outcome': 'A'},
            {'action': {'action': 'type'}, 'reward': 1.0, 'action_outcome': 'A'},
            {'action': {'action': 'click'}, 'reward': 1.0, 'action_outcome': 'A'},
        ]
    ]
    
    print("=" * 60)
    print("模拟训练流程: invalid 动作立即终止任务")
    print("=" * 60)
    
    for task_idx, task in enumerate(tasks):
        print(f"\n任务 {task_idx + 1}: {task}")
        print("-" * 60)
        
        results = task_results[task_idx]
        
        for step_idx, result in enumerate(results):
            print(f"\n  Step {step_idx + 1}:")
            print(f"    动作: {result['action']['action']}")
            print(f"    结果: {result.get('action_outcome')}")
            print(f"    奖励: {result['reward']}")
            
            # 🔥 关键逻辑: 检测到 invalid 立即终止
            if result['action']['action'] == 'invalid':
                print(f"\n  ⚠️  检测到 invalid 动作,立即终止任务并进入下一个任务")
                print(f"     (避免浪费时间,快速进入下一个任务)")
                break
        
        print(f"\n  任务 {task_idx + 1} 完成 (执行了 {step_idx + 1} 步)")
    
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
优势:
1. 避免在无效输出上浪费时间
2. 快速收集多样化的训练数据
3. 模型会更快学习到正确的输出格式
4. 训练早期可以快速迭代多个任务

预期效果:
- Task 1: 1 步后终止 (invalid)
- Task 2: 1 步后终止 (invalid) 
- Task 3: 正常执行 3 步

总共只用了 5 步就完成了 3 个任务,而不是卡在前两个任务上!
    """)

if __name__ == "__main__":
    simulate_training_step()
