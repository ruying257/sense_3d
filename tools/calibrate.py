import cv2
import numpy as np
import pyrealsense2 as rs
import rtde_receive
import time
import json

# ================= 配置参数 =================
# 棋盘格参数 (根据你的图片计数)
BOARD_SIZE = (11, 8)  # (列数, 行数) - 内部角点数
SQUARE_SIZE = 0.020   # 方格边长，单位：米

# 机器人 IP 地址
ROBOT_IP = "192.168.31.100"  # 请修改为实际 UR12e 的 IPn

# ================= 1. 初始化连接 =================
def init_sensors():
    # 初始化 Realsense D405
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    # D405 建议开启深度对齐或只用RGB，这里做手眼标定只用RGB流即可
    
    print("正在连接 Realsense...")
    pipeline_profile = pipeline.start(config)
    
    # 获取相机内参
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
    intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
    camera_matrix = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1]
    ])
    dist_coeffs = np.array(intrinsics.coeffs)
    
    # 初始化 UR 接收接口
    print(f"正在连接 UR 机器人 ({ROBOT_IP})...")
    try:
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    except Exception as e:
        print("机器人连接失败，请检查IP或网络。")
        exit()

    return pipeline, rtde_r, camera_matrix, dist_coeffs

# ================= 2. 标定板检测与计算 =================
def find_chessboard_pose(image, cam_matrix, dist, board_size, square_size):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 寻找角点
    ret, corners = cv2.findChessboardCorners(gray, board_size, None)
    
    if ret:
        # 亚像素级精确化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        
        # 定义世界坐标系下的角点位置 (Z=0)
        objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
        objp = objp * square_size
        
        # PnP 求解: 计算标定板相对于相机的位姿 (cPt)
        # rvec: 旋转向量, tvec: 平移向量
        _, rvec, tvec = cv2.solvePnP(objp, corners2, cam_matrix, dist)
        
        # 绘制用于可视化
        cv2.drawChessboardCorners(image, board_size, corners2, ret)
        return True, rvec, tvec, image
    
    return False, None, None, image

# ================= 3. 主程序流程 =================
def main():
    pipeline, rtde_r, camera_matrix, dist_coeffs = init_sensors()
    
    # 存储用于标定的数据
    R_gripper2base = [] # 机器人旋转
    t_gripper2base = [] # 机器人平移
    R_target2cam = []   # 标定板旋转
    t_target2cam = []   # 标定板平移
    
    print("\n================ 开始采集 ================")
    print("操作指南：")
    print("1. 手动移动机械臂到不同位置（改变角度和高度）。")
    print("2. 确保棋盘格完整出现在画面中。")
    print("3. 按 'c' 键采集当前帧。")
    print("4. 采集至少 15 组数据后，按 'q' 键开始计算。")
    
    count = 0
    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue
            
            img = np.asanyarray(color_frame.get_data())
            display_img = img.copy()
            
            # 实时尝试检测以辅助对齐，但此时不记录数据
            ret, _, _, viz_img = find_chessboard_pose(display_img, camera_matrix, dist_coeffs, BOARD_SIZE, SQUARE_SIZE)
            
            cv2.imshow('Realsense D405 - Hand Eye Calibration', viz_img)
            
            key = cv2.waitKey(1)
            
            if key & 0xFF == ord('c'):
                if ret:
                    # 1. 获取 UR 当前位姿 (X, Y, Z, Rx, Ry, Rz) - 轴角形式
                    # getActualTCPPose 返回的是 Base 到 TCP 的变换
                    tcp_pose = rtde_r.getActualTCPPose()
                    
                    t_g2b = np.array(tcp_pose[0:3])
                    r_g2b_vec = np.array(tcp_pose[3:6])
                    
                    # 将轴角转换为旋转矩阵
                    R_g2b, _ = cv2.Rodrigues(r_g2b_vec)
                    
                    # 2. 获取相机 PnP 结果
                    valid, r_t2c, t_t2c, _ = find_chessboard_pose(img, camera_matrix, dist_coeffs, BOARD_SIZE, SQUARE_SIZE)
                    
                    # 将相机检测到的旋转向量转为矩阵
                    R_t2c, _ = cv2.Rodrigues(r_t2c)
                    
                    # 存入列表
                    R_gripper2base.append(R_g2b)
                    t_gripper2base.append(t_g2b)
                    R_target2cam.append(R_t2c)
                    t_target2cam.append(t_t2c)
                    
                    count += 1
                    print(f"已采集第 {count} 组数据...")
                else:
                    print("未检测到棋盘格，采集失败！")
            
            elif key & 0xFF == ord('q'):
                if count < 5:
                    print("数据太少，请继续采集。")
                else:
                    break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    # ================= 4. 计算手眼矩阵 =================
    print("\n正在计算手眼矩阵 (Eye-in-Hand)...")
    
    # 核心函数: calibrateHandEye
    # 输入：机器人末端相对于基座的 R,t 和 标定板相对于相机的 R,t
    # 输出：相机相对于机器人末端的旋转和平移 (gPc / ePc)
    
    try:
        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base, 
            t_gripper2base, 
            R_target2cam, 
            t_target2cam, 
            method=cv2.CALIB_HAND_EYE_TSAI
        )
        
        print("\n======== 标定结果 (ePc) ========")
        print("旋转矩阵 (Rotation Matrix 3x3):")
        print(R_cam2gripper)
        print("\n平移向量 (Translation Vector 3x1, meters):")
        print(t_cam2gripper)
        
        # 构建 4x4 齐次变换矩阵
        H_ePc = np.eye(4)
        H_ePc[0:3, 0:3] = R_cam2gripper
        H_ePc[0:3, 3] = t_cam2gripper.reshape(3)
        
        print("\n齐次变换矩阵 (Homogeneous Matrix 4x4):")
        with np.printoptions(suppress=True, precision=6):
            print(H_ePc)
            
        # 保存结果
        np.savetxt("result_ePc.txt", H_ePc, fmt='%.8f')
        print("\n结果已保存至 result_ePc.txt")
        
    except Exception as e:
        print(f"标定计算出错: {e}")

if __name__ == "__main__":
    main()