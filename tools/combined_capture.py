#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D405相机和UR机械臂联合数据采集程序

# ============================================================================
# 文件信息
# ============================================================================
# 文件名: combined_capture.py
# 功能描述: 联合采集D405相机的RGB图像、深度信息和UR机械臂的TCP位姿
# 通讯方式: 
#   - D405相机: 使用pyrealsense2库
#   - UR机械臂: 使用rtde_receive库
# 程序结构:
#   1. 初始化相机和机械臂连接
#   2. 创建数据存储目录结构
#   3. 实时显示相机图像
#   4. 按键触发数据采集
#   5. 保存数据到对应文件夹
# 坐标系说明:
#   - 相机坐标系: 遵循OpenCV坐标系
#   - 机械臂坐标系: UR基座坐标系
# 运行命令:
#   python combined_capture.py
# 安全警告:
#   - 运行前请确保机械臂处于安全模式
#   - 请勿在机械臂运动时进行数据采集
#   - 确保相机和机械臂的工作空间不发生干涉
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time
import yaml
import rtde_receive
import sys


class CombinedCapture:
    """D405相机和UR机械臂联合数据采集类"""
    
    def __init__(self, output_dir="data", robot_ip="192.168.31.55"):
        """
        初始化联合采集器
        
        参数:
            output_dir: 数据存储目录
            robot_ip: UR机械臂IP地址
        """
        # 配置参数
        self.output_dir = output_dir
        self.robot_ip = robot_ip
        
        # 相机相关
        self.pipeline = None
        self.config = None
        self.align = None
        self.current_depth_frame = None
        self.current_color_frame = None
        
        # 机械臂相关
        self.rtde_r = None
        
        # 采集状态
        self.is_running = False
        self.clicked_point = None
        
        # 创建目录结构
        self._create_directory_structure()
        
        # 初始化采集计数（从现有文件中找到最大序号+1开始）
        self.capture_count = self._get_next_capture_count()
        
        # 初始化相机
        self._initialize_camera()
        
        # 初始化机械臂连接
        self._initialize_robot()
        
        # 创建显示窗口
        self._create_windows()
    
    def _create_directory_structure(self):
        """
        创建数据存储目录结构
        目录结构:
        - data/
          - color/         # RGB图像
          - depth/         # 深度图(可视化)
          - depth_raw/     # 原始深度数据(NPY)
          - pose/          # 机械臂位姿(YAML)
        """
        directories = [
            "color",           # RGB图像
            "depth",           # 深度图(可视化)
            "depth_raw",       # 原始深度数据(NPY)
            "pose"             # 机械臂位姿(YAML)
        ]
        
        for dir_name in directories:
            dir_path = os.path.join(self.output_dir, dir_name)
            os.makedirs(dir_path, exist_ok=True)
            print(f"创建目录: {dir_path}")
    
    def _initialize_camera(self):
        """
        初始化D405相机
        """
        try:
            # 创建管道和配置
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            
            # 启用深度流和彩色流
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            # 启动管道
            pipeline_profile = self.pipeline.start(self.config)
            
            # 获取设备信息
            device = pipeline_profile.get_device()
            device_name = device.get_info(rs.camera_info.name)
            device_serial = device.get_info(rs.camera_info.serial_number)
            
            print(f"相机初始化成功: {device_name} (SN: {device_serial})")
            
            # 创建对齐对象（深度对齐到彩色）
            self.align = rs.align(rs.stream.color)
            
        except Exception as e:
            print(f"相机初始化失败: {e}")
            raise
    
    def _initialize_robot(self):
        """
        初始化UR机械臂连接
        """
        print(f"正在连接到机械臂 {self.robot_ip} ...")
        try:
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            # 立即测试连接是否真正有效
            test_pose = self.rtde_r.getActualTCPPose()
            print("机械臂连接成功！")
            print(f"  初始位姿: {test_pose}")
        except Exception as e:
            print(f"机械臂连接失败: {e}")
            print("警告: 机械臂连接失败，将只采集相机数据")
            self.rtde_r = None  # 确保rtde_r为None，避免后续错误
    
    def _reconnect_robot(self):
        """
        尝试重新连接机械臂
        """
        print(f"尝试重新连接机械臂 {self.robot_ip} ...")
        try:
            # 如果旧对象存在，尝试断开（虽然可能已经断了）
            if self.rtde_r:
                try:
                    self.rtde_r.disconnect()
                except:
                    pass
            
            # 重新实例化接口
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            
            # 测试重连是否真正成功
            test_pose = self.rtde_r.getActualTCPPose()
            print("机械臂重连成功！")
            return True
        except Exception as e:
            print(f"机械臂重连失败: {e}")
            self.rtde_r = None  # 确保rtde_r为None
            return False
        
    def _create_windows(self):
        """
        创建显示窗口
        """
        # 创建窗口
        cv2.namedWindow('Combined Capture - RGB Image', cv2.WINDOW_NORMAL)
        # cv2.namedWindow('Combined Capture - Depth Map', cv2.WINDOW_NORMAL)  # 注释掉深度图窗口
        # cv2.namedWindow('Combined Capture - Control Panel', cv2.WINDOW_NORMAL)  # 注释掉控制面板窗口
        
        # 设置鼠标回调
        cv2.setMouseCallback('Combined Capture - RGB Image', self._mouse_callback)
        # cv2.setMouseCallback('Combined Capture - Depth Map', self._mouse_callback)  # 注释掉深度图窗口的鼠标回调
        
        # 调整窗口大小
        cv2.resizeWindow('Combined Capture - RGB Image', 640, 480)
        # cv2.resizeWindow('Combined Capture - Depth Map', 640, 480)  # 注释掉深度图窗口大小调整
        # cv2.resizeWindow('Combined Capture - Control Panel', 400, 200)  # 注释掉控制面板窗口大小调整
    
    def _mouse_callback(self, event, x, y, flags, param):
        """
        鼠标点击回调函数
        
        参数:
            event: 鼠标事件类型
            x: 鼠标X坐标
            y: 鼠标Y坐标
            flags: 鼠标标志
            param: 附加参数
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)
            print(f"点击位置: ({x}, {y})")
            
            # 获取点击位置的深度信息
            self._get_click_info(x, y)
    
    def _get_click_info(self, x, y):
        """
        获取点击位置的详细信息
        
        参数:
            x: 鼠标X坐标
            y: 鼠标Y坐标
        """
        if hasattr(self, 'current_depth_frame') and hasattr(self, 'current_color_frame'):
            try:
                # 获取深度值
                depth_value = self.current_depth_frame.get_distance(x, y)
                
                # 获取彩色值
                color_image = np.asanyarray(self.current_color_frame.get_data())
                bgr_value = color_image[y, x]
                
                # 转换为RGB
                rgb_value = [bgr_value[2], bgr_value[1], bgr_value[0]]
                
                print(f"点击位置: ({x}, {y}), 深度值: {depth_value:.3f}米, RGB: {rgb_value}")
                
            except Exception as e:
                print(f"获取点击信息失败: {e}")
    
    def _process_frames(self):
        """
        处理相机帧数据
        
        返回:
            depth_image: 深度图像数组
            color_image: 彩色图像数组
        """
        try:
            # 等待帧数据
            frames = self.pipeline.wait_for_frames()
            
            # 对齐深度帧到彩色帧
            aligned_frames = self.align.process(frames)
            
            # 获取对齐后的帧
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                return None, None
            
            # 转换为numpy数组
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # 保存当前帧引用（用于点击信息获取）
            self.current_depth_frame = depth_frame
            self.current_color_frame = color_frame
            
            return depth_image, color_image
            
        except Exception as e:
            print(f"处理帧数据失败: {e}")
            return None, None
    
    def _create_depth_colormap(self, depth_image):
        """
        创建深度图彩色映射
        
        参数:
            depth_image: 深度图像数组
            
        返回:
            depth_colormap: 彩色深度图
        """
        # 应用颜色映射（JET色彩）
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03), 
            cv2.COLORMAP_JET
        )
        return depth_colormap
    
    def _create_control_panel(self):
        """
        创建控制面板图像
        
        返回:
            panel: 控制面板图像
        """
        panel = np.zeros((200, 400, 3), dtype=np.uint8)
        
        # 添加文字信息
        cv2.putText(panel, "Combined Capture Control Panel", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 显示采集计数
        count_text = f"Capture Count: {self.capture_count}"
        cv2.putText(panel, count_text, (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 显示操作说明
        instructions = [
            "Click on image to get pixel info",
            "Press 'c' to capture data",
            "Press 'q' to quit"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(panel, instruction, (10, 100 + i*30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return panel
    
    def _get_robot_pose(self):
        """
        获取机械臂当前TCP位姿（包含自动重连机制）
        增强连接检测，确保在未开远程模式时正确返回默认值
        
        返回:
            pose: 机械臂TCP位姿 [x, y, z, rx, ry, rz]
        """
        # 默认位姿（全0）
        default_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        
        # 首先检查rtde_r是否存在
        if not self.rtde_r:
            print("[连接错误] 机械臂接口未初始化")
            return default_pose
        
        # 尝试读取数据，增加更严格的错误处理
        try:
            # 双重检查连接状态
            if hasattr(self.rtde_r, 'isConnected') and self.rtde_r.isConnected():
                # 直接获取位姿，不依赖缓存
                pose = self.rtde_r.getActualTCPPose()
                # 验证获取的位姿是否有效
                if pose and len(pose) == 6:
                    return pose
                else:
                    raise RuntimeError("获取的位姿数据无效")
            else:
                raise RuntimeError("RTDE连接已断开")
                
        except Exception as e:
            print(f"[连接中断] 获取位姿失败: {e}")
            
            # 检查是否是远程模式问题
            if "not in remote control mode" in str(e).lower() or "remote" in str(e).lower():
                print("[错误] 机械臂未处于远程模式！")
                return default_pose
            
            print("正在尝试自动重连...")
            
            # 尝试执行重连
            if self._reconnect_robot():
                # 重连成功后，再次尝试读取
                try:
                    pose = self.rtde_r.getActualTCPPose()
                    return pose
                except Exception as e2:
                    print(f"重连后读取依然失败: {e2}")
            
            print("[警告] 无法获取机械臂位姿，使用默认值")
            return default_pose
    
    def _get_next_capture_count(self):
        """
        获取下一个采集计数，从现有文件中找到最大序号+1
        
        返回:
            next_count: 下一个采集计数
        """
        import glob
        import re
        
        max_count = 0
        
        # 检查所有数据文件夹中的文件
        folders_to_check = [
            "color",           # RGB图像
            "depth",           # 深度图
            "depth_raw",       # 原始深度数据
            "pose"             # 机械臂位姿
        ]
        
        for folder in folders_to_check:
            folder_path = os.path.join(self.output_dir, folder)
            if not os.path.exists(folder_path):
                continue
            
            # 根据文件夹类型确定文件名模式
            if folder == "color":
                pattern = os.path.join(folder_path, "color*.png")
                regex = r"color(\d{2})\.png"
            elif folder == "depth":
                pattern = os.path.join(folder_path, "depth_*.png")
                regex = r"depth_(\d{2})\.png"
            elif folder == "depth_raw":
                pattern = os.path.join(folder_path, "depth_raw_*.npy")
                regex = r"depth_raw_(\d{2})\.npy"
            elif folder == "pose":
                pattern = os.path.join(folder_path, "pose_*.yaml")
                regex = r"pose_(\d{2})\.yaml"
            else:
                continue
            
            # 查找匹配的文件
            files = glob.glob(pattern)
            
            # 提取序号并更新最大计数
            for file in files:
                match = re.search(regex, os.path.basename(file))
                if match:
                    count = int(match.group(1))
                    max_count = max(max_count, count)
        
        # 返回下一个计数
        return max_count + 1
    
    def _save_capture_data(self, depth_image, color_image):
        """
        保存采集数据
        
        参数:
            depth_image: 深度图像数组
            color_image: 彩色图像数组
        """
        try:
            # 生成文件名（格式：00, 01, 02...）
            filename_index = f"{self.capture_count:02d}"
            
            # 1. 保存彩色图像
            color_file = os.path.join(self.output_dir, "color", f"color{filename_index}.png")
            cv2.imwrite(color_file, color_image)
            print(f"保存RGB图像: {color_file}")
            
            # 2. 保存深度图（可视化）
            depth_colormap = self._create_depth_colormap(depth_image)
            depth_file = os.path.join(self.output_dir, "depth", f"depth_{filename_index}.png")
            cv2.imwrite(depth_file, depth_colormap)
            print(f"保存深度图: {depth_file}")
            
            # 3. 保存原始深度数据（NPY格式）
            depth_raw_file = os.path.join(self.output_dir, "depth_raw", f"depth_raw_{filename_index}.npy")
            np.save(depth_raw_file, depth_image)
            print(f"保存原始深度数据: {depth_raw_file}")
            
            # 4. 保存机械臂位姿（YAML格式）
            pose = self._get_robot_pose()
            pose_file = os.path.join(self.output_dir, "pose", f"pose_{filename_index}.yaml")
            
            # 构造YAML数据
            pose_data = {
                "pose": [float(p) for p in pose]
            }
            
            with open(pose_file, 'w', encoding='utf-8') as f:
                yaml.dump(pose_data, f, default_flow_style=False, sort_keys=False)
            print(f"保存机械臂位姿: {pose_file}")
            print(f"位姿数据: {pose_data['pose']}")
            
            # 增加采集计数
            self.capture_count += 1
            print(f"采集完成，当前计数: {self.capture_count}")
            
        except Exception as e:
            print(f"保存数据失败: {e}")
    
    def run(self):
        """
        运行联合采集程序
        """
        print("=== D405相机和UR机械臂联合数据采集程序 ===")
        print("操作说明:")
        print("- 点击图像获取像素信息")
        print("- 按 'c' 键采集当前数据")
        print("- 按 'q' 键退出程序")
        print("=" * 60)
        
        self.is_running = True
        
        try:
            while self.is_running:
                # 处理帧数据
                depth_image, color_image = self._process_frames()
                
                if depth_image is None or color_image is None:
                    continue
                
                # 创建深度彩色图
                depth_colormap = self._create_depth_colormap(depth_image)
                
                # 创建控制面板
                control_panel = self._create_control_panel()
                
                # 显示图像
                cv2.imshow('Combined Capture - RGB Image', color_image)
                # cv2.imshow('Combined Capture - Depth Map', depth_colormap)  # 注释掉深度图显示
                # cv2.imshow('Combined Capture - Control Panel', control_panel)  # 注释掉控制面板显示
                
                # 键盘输入处理
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):  # 退出
                    self.is_running = False
                elif key == ord('c'):  # 采集数据
                    print("\n=== 开始采集数据 ===")
                    self._save_capture_data(depth_image, color_image)
                    print("=== 采集完成 ===\n")
        
        except Exception as e:
            print(f"运行错误: {e}")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """
        清理资源
        """
        print("正在清理资源...")
        
        if self.pipeline:
            self.pipeline.stop()
        
        cv2.destroyAllWindows()
        print("程序已退出")


# ==============================================================================
# 主函数
# ==============================================================================

def main():
    """
    主函数
    """
    import argparse
    
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="D405相机和UR机械臂联合数据采集程序")
    
    # 添加命令行参数
    parser.add_argument(
        "output_dir", 
        nargs="?", 
        default="data", 
        help="数据存储目录路径 (默认: 'data')"
    )
    
    parser.add_argument(
        "--robot-ip", 
        default="192.168.31.55", 
        help="UR机械臂IP地址 (默认: '192.168.31.55')"
    )
    
    # 解析命令行参数
    args = parser.parse_args()
    
    # 创建联合采集器实例
    capture = CombinedCapture(output_dir=args.output_dir, robot_ip=args.robot_ip)
    
    # 运行采集程序
    capture.run()


if __name__ == "__main__":
    main()