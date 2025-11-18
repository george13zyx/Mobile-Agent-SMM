"""
分布式训练模块

这个包包含 Mobile-Agent-v3 分布式训练系统的所有组件。

组件说明:
-----------
核心模块:
    - server.py: 训练服务器 (运行在有大显存的机器上)
    - client.py: 训练客户端 (运行在连接 Android 设备的机器上)

启动脚本:
    - start_server.py: 快速启动服务器
    - start_client.py: 快速启动客户端

测试工具:
    - test_server.py: 测试服务器连接和功能
    - test_connection.py: 测试网络连通性

文档:
    - README.md: 完整的设置和使用指南
    - SETUP.md: 快速设置指南
    - QUICK_REFERENCE.md: 快速参考卡片

架构:
-----
    客户端 (8GB GPU)  ──轨迹──>  服务器 (24GB+ GPU)
       推理模式                    梯度更新
       收集数据                    保存检查点

快速开始:
---------
    # 服务器端
    cd training/distributed
    python start_server.py
    
    # 客户端
    python start_client.py

详细文档请查看 README.md
"""

__version__ = "1.0.0"
__author__ = "Mobile-Agent-v3 Team"

# 导出主要组件 (如果需要作为包导入)
__all__ = [
    'server',
    'client',
]
