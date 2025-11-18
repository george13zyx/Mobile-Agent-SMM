"""
测试网络连通性 - 在客户端运行以测试能否连接服务器

用法:
    python test_connection.py --server_ip 192.168.1.100 --port 8000
"""

import argparse
import socket
import requests
import time


def test_ping(host):
    """测试基本网络连通性"""
    print(f"\n{'='*70}")
    print(f"测试 1: Ping 主机 {host}")
    print(f"{'='*70}")
    
    import platform
    import subprocess
    
    param = '-n' if platform.system().lower() == 'windows' else '-c'
    command = ['ping', param, '1', host]
    
    try:
        result = subprocess.run(command, capture_output=True, timeout=5)
        if result.returncode == 0:
            print(f"✓ 主机 {host} 可达")
            return True
        else:
            print(f"✗ 主机 {host} 不可达")
            return False
    except Exception as e:
        print(f"✗ Ping 失败: {e}")
        return False


def test_tcp_connection(host, port):
    """测试 TCP 端口连通性"""
    print(f"\n{'='*70}")
    print(f"测试 2: TCP 连接 {host}:{port}")
    print(f"{'='*70}")
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(5)
    
    try:
        result = sock.connect_ex((host, port))
        if result == 0:
            print(f"✓ 端口 {port} 已开放")
            sock.close()
            return True
        else:
            print(f"✗ 端口 {port} 未开放或被防火墙阻止")
            print(f"  错误代码: {result}")
            sock.close()
            return False
    except socket.timeout:
        print(f"✗ 连接超时")
        return False
    except Exception as e:
        print(f"✗ 连接失败: {e}")
        return False


def test_http_health(server_url):
    """测试 HTTP 健康检查"""
    print(f"\n{'='*70}")
    print(f"测试 3: HTTP 健康检查")
    print(f"{'='*70}")
    
    try:
        print(f"正在连接 {server_url}/health ...")
        response = requests.get(f"{server_url}/health", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ 服务器响应正常!")
            print(f"  状态: {data.get('status')}")
            print(f"  GPU: {data.get('gpu_info')}")
            print(f"  模型加载: {data.get('model_loaded')}")
            return True
        else:
            print(f"✗ 服务器响应异常")
            print(f"  状态码: {response.status_code}")
            return False
            
    except requests.exceptions.Timeout:
        print(f"✗ 请求超时 (>10秒)")
        print(f"  可能原因:")
        print(f"  - 服务器负载过高")
        print(f"  - 网络延迟过大")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"✗ 连接错误: {e}")
        print(f"  可能原因:")
        print(f"  - 服务器未启动")
        print(f"  - 防火墙阻止")
        print(f"  - URL 错误")
        return False
    except Exception as e:
        print(f"✗ 请求失败: {e}")
        return False


def test_latency(server_url, num_requests=5):
    """测试网络延迟"""
    print(f"\n{'='*70}")
    print(f"测试 4: 网络延迟 ({num_requests} 次请求)")
    print(f"{'='*70}")
    
    latencies = []
    
    for i in range(num_requests):
        try:
            start = time.time()
            response = requests.get(f"{server_url}/health", timeout=5)
            end = time.time()
            
            if response.status_code == 200:
                latency = (end - start) * 1000  # 转换为毫秒
                latencies.append(latency)
                print(f"  请求 {i+1}: {latency:.1f} ms")
            else:
                print(f"  请求 {i+1}: 失败 (状态码 {response.status_code})")
                
        except Exception as e:
            print(f"  请求 {i+1}: 失败 ({e})")
    
    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        print(f"\n✓ 延迟统计:")
        print(f"  平均: {avg_latency:.1f} ms")
        print(f"  最小: {min_latency:.1f} ms")
        print(f"  最大: {max_latency:.1f} ms")
        
        # 评估延迟
        if avg_latency < 50:
            print(f"  评价: 优秀 (本地网络)")
        elif avg_latency < 200:
            print(f"  评价: 良好 (局域网)")
        elif avg_latency < 500:
            print(f"  评价: 一般 (可用)")
        else:
            print(f"  评价: 较差 (训练可能很慢)")
        
        return True
    else:
        print(f"✗ 所有请求都失败")
        return False


def main():
    parser = argparse.ArgumentParser(description="测试训练服务器网络连通性")
    parser.add_argument("--server_ip", type=str, required=True, help="服务器 IP 地址")
    parser.add_argument("--port", type=int, default=8000, help="服务器端口")
    
    args = parser.parse_args()
    
    server_url = f"http://{args.server_ip}:{args.port}"
    
    print("\n" + "="*70)
    print("Mobile-Agent-v3 服务器连通性测试")
    print("="*70)
    print(f"目标服务器: {server_url}")
    
    results = []
    
    # 1. Ping 测试
    results.append(("Ping 主机", test_ping(args.server_ip)))
    
    # 2. TCP 连接测试
    results.append(("TCP 连接", test_tcp_connection(args.server_ip, args.port)))
    
    # 如果 TCP 连接失败,提示检查防火墙
    if not results[-1][1]:
        print("\n⚠️  TCP 连接失败,请检查:")
        print("  1. 服务器是否已启动")
        print("  2. 服务器防火墙是否开放端口 " + str(args.port))
        print("\n  Windows 防火墙命令:")
        print(f"    netsh advfirewall firewall add rule name=\"Training Server\" dir=in action=allow protocol=TCP localport={args.port}")
        print("\n  Linux 防火墙命令:")
        print(f"    sudo ufw allow {args.port}/tcp")
    
    # 3. HTTP 健康检查
    results.append(("HTTP 健康", test_http_health(server_url)))
    
    # 4. 延迟测试
    if results[-1][1]:  # 只有健康检查成功才测延迟
        results.append(("网络延迟", test_latency(server_url)))
    
    # 总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    for name, success in results:
        status = "✓" if success else "✗"
        print(f"  {status} {name}")
    
    passed = sum(1 for _, s in results if s)
    total = len(results)
    print(f"\n通过: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 所有测试通过! 可以开始训练了。")
        print(f"\n下一步:")
        print(f"  1. 在客户端启动: python start_client.py")
        print(f"  2. 确保已修改 start_client.py 中的 SERVER_URL 为: {server_url}")
    else:
        print("\n⚠️  部分测试失败,请解决上述问题后再试。")
        
        # 常见问题排查
        print("\n常见问题排查:")
        if not results[0][1]:  # Ping 失败
            print("  • Ping 失败: 检查 IP 地址是否正确,网络是否连通")
        if not results[1][1]:  # TCP 失败
            print("  • TCP 失败: 检查服务器是否启动,防火墙是否开放端口")
        if len(results) > 2 and not results[2][1]:  # HTTP 失败
            print("  • HTTP 失败: 服务器可能未完全启动或崩溃,检查服务器日志")


if __name__ == "__main__":
    main()
