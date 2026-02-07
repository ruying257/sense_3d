import open3d as o3d
import numpy as np
import cv2
import os
import yaml
import sys

class AutoPointCloudFusionWithICP:
    def __init__(self, data_dir="data", max_depth=0.6, min_depth=0.0):
        """
        初始化相机参数与深度截断范围
        
        # ============================================================================
        # 文件信息
        # ============================================================================
        # 文件名: auto_fusion_icp.py
        # 功能描述: 自动读取 data 文件夹中的数据并进行点云融合，使用 ICP 提高精度
        # 通讯方式: 读取本地文件
        # 程序结构:
        #   1. 初始化相机参数
        #   2. 读取 data 文件夹中的数据
        #   3. 处理每个视角的数据
        #   4. 使用 ICP 进行点云配准
        #   5. 融合点云
        #   6. 显示和保存结果
        # 坐标系说明:
        #   - 相机坐标系: 遵循OpenCV坐标系
        #   - 机械臂坐标系: UR基座坐标系
        # 运行命令:
        #   python auto_fusion_icp.py
        # 安全警告:
        #   - 确保 data 文件夹中存在有效的数据
        # ============================================================================
        """

        # ================== 1. 设置相机内参 ==================
        # 假设图像分辨率为 640x480
        self.width = 640
        self.height = 480
        
        self.fx = 397.19878393159348
        self.fy = 398.50669343385761
        self.cx = 326.55217981499806
        self.cy = 241.09946937688389
        
        # 深度比例因子: 10000 (即 raw_value / 10000 = meter)
        self.depth_scale = 10000.0 
        
        # 保存截断参数
        self.max_depth = max_depth
        self.min_depth = min_depth
        
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.fx, self.fy, self.cx, self.cy
        )
        
        # 数据存储目录
        self.data_dir = data_dir
        
        # 检查目录结构
        self._check_directory_structure()

    def _check_directory_structure(self):
        """
        检查数据目录结构是否正确
        """
        required_dirs = ["color", "depth_raw", "pose"]
        
        for dir_name in required_dirs:
            dir_path = os.path.join(self.data_dir, dir_name)
            if not os.path.exists(dir_path):
                raise FileNotFoundError(f"数据目录不存在: {dir_path}")
            print(f"找到目录: {dir_path}")

    def get_transform_matrix(self, x, y, z, rx, ry, rz):
        """
        将位姿 (x, y, z, rx, ry, rz) 转换为 4x4 变换矩阵
        输入:
            x, y, z: 位移 (单位必须为米，与点云一致)
            rx, ry, rz: 旋转向量 (Rotation Vector / Axis-Angle), 单位为弧度
        """
        # 旋转向量 -> 旋转矩阵
        r_vec = np.array([rx, ry, rz], dtype=np.float64)
        R_matrix, _ = cv2.Rodrigues(r_vec)

        # 构建 4x4 矩阵
        T = np.identity(4)
        T[0:3, 0:3] = R_matrix
        T[0:3, 3] = [x, y, z]
        return T

    def process_view(self, rgb_path, depth_npy_path, pose):
        """
        处理单个视角：读取 -> 深度截断 -> 生成点云 -> 转换到基座坐标系
        pose: list or tuple [x, y, z, rx, ry, rz]
        """
        # 1. 读取 RGB
        rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            raise FileNotFoundError(f"无法找到图片: {rgb_path}")
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

        # 2. 读取 Depth (NPY)
        try:
            depth_data = np.load(depth_npy_path)
            depth_data = depth_data.astype(np.float32) # 确保是float32
        except FileNotFoundError:
            raise FileNotFoundError(f"无法找到深度文件: {depth_npy_path}")

        # ================== 新增：深度截断逻辑 ==================
        # 将原始数据转换为米，用于判断
        depth_in_meters = depth_data / self.depth_scale
        
        # 创建掩码：只保留 (min_depth < d < max_depth) 的像素
        valid_mask = (depth_in_meters > self.min_depth) & (depth_in_meters < self.max_depth)
        
        # 应用掩码：不满足条件的深度设为 0 (Open3D 会自动忽略深度为0的点)
        depth_data[~valid_mask] = 0
        # ========================================================

        # 3. 生成 Open3D 图像对象
        o3d_rgb = o3d.geometry.Image(rgb_img)
        o3d_depth = o3d.geometry.Image(depth_data)

        # 4. 创建 RGBD (保留原始颜色，不转灰度)
        # 注意：这里 depth_trunc 设置为一个较大的值，因为我们已经在上面手动 Mask 过了
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_rgb, o3d_depth, 
            depth_scale=self.depth_scale, 
            depth_trunc=2.0, 
            convert_rgb_to_intensity=False
        )

        # 5. 生成点云
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intrinsic)

        # 6. 坐标变换 (Camera Frame -> Base Frame)
        x, y, z, rx, ry, rz = pose
        T_base_cam = self.get_transform_matrix(x, y, z, rx, ry, rz)
        pcd.transform(T_base_cam)
        
        return pcd
    
    def load_pose_from_yaml(self, pose_path):
        """
        从 YAML 文件中读取位姿数据
        
        参数:
            pose_path: YAML 文件路径
            
        返回:
            pose: 位姿列表 [x, y, z, rx, ry, rz]
        """
        try:
            with open(pose_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                if 'pose' in data:
                    return data['pose']
                else:
                    raise ValueError(f"YAML 文件中缺少 'pose' 字段: {pose_path}")
        except Exception as e:
            raise Exception(f"读取位姿文件失败: {e}")
    
    def get_data_files(self):
        """
        获取所有数据文件
        
        返回:
            data_files: 数据文件列表，每个元素包含 (rgb_path, depth_path, pose_path)
        """
        data_files = []
        
        # 获取所有 pose 文件
        pose_files = sorted([f for f in os.listdir(os.path.join(self.data_dir, "pose")) if f.endswith(".yaml")])
        
        for pose_file in pose_files:
            # 提取索引
            # pose_00.yaml -> 00
            index = pose_file.split("_")[1].split(".")[0]
            
            # 构建文件路径
            rgb_path = os.path.join(self.data_dir, "color", f"color{index}.png")
            depth_path = os.path.join(self.data_dir, "depth_raw", f"depth_raw_{index}.npy")
            pose_path = os.path.join(self.data_dir, "pose", pose_file)
            
            # 检查文件是否存在
            if os.path.exists(rgb_path) and os.path.exists(depth_path) and os.path.exists(pose_path):
                data_files.append((rgb_path, depth_path, pose_path))
                print(f"找到数据对: {index}")
            else:
                print(f"[警告] 数据不完整，跳过: {index}")
                print(f"  RGB: {rgb_path} {'✓' if os.path.exists(rgb_path) else '✗'}")
                print(f"  Depth: {depth_path} {'✓' if os.path.exists(depth_path) else '✗'}")
                print(f"  Pose: {pose_path} {'✓' if os.path.exists(pose_path) else '✗'}")
        
        return data_files
    
    def run_icp_registration(self, source, target, max_correspondence_distance=0.2):
        """
        使用 ICP 算法进行点云配准
        
        参数:
            source: 源点云
            target: 目标点云
            max_correspondence_distance: 最大对应点距离
            
        返回:
            registered_source: 配准后的源点云
            transformation: 配准变换矩阵
        """
        # 计算法线
        source.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        target.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        
        # 应用 ICP
        print("执行 ICP 配准...")
        icp_result = o3d.pipelines.registration.registration_icp(
            source,
            target,
            max_correspondence_distance,
            np.identity(4),  # 初始变换矩阵
            o3d.pipelines.registration.TransformationEstimationPointToPlane()
        )
        
        print(f"ICP 配准完成，拟合度: {icp_result.fitness:.4f}, RMSE: {icp_result.inlier_rmse:.4f}")
        
        # 应用变换
        registered_source = source.transform(icp_result.transformation)
        
        return registered_source, icp_result.transformation
    
    def run(self):
        """
        运行自动点云融合流程，使用 ICP 提高精度
        """
        print("=== 自动点云融合程序 (带 ICP 配准) ===")
        print(f"数据目录: {self.data_dir}")
        
        # 获取数据文件
        data_files = self.get_data_files()
        
        if len(data_files) == 0:
            print("没有找到有效的数据文件")
            return
        
        print(f"找到 {len(data_files)} 个有效数据对")
        
        # 处理每个视角
        point_clouds = []
        
        for i, (rgb_path, depth_path, pose_path) in enumerate(data_files):
            print(f"\n正在处理视角 {i+1}/{len(data_files)}...")
            print(f"  RGB: {rgb_path}")
            print(f"  Depth: {depth_path}")
            print(f"  Pose: {pose_path}")
            
            try:
                # 读取位姿
                pose = self.load_pose_from_yaml(pose_path)
                print(f"  位姿: {pose}")
                
                # 处理视角
                pcd = self.process_view(rgb_path, depth_path, pose)
                point_clouds.append(pcd)
                
                print(f"  点云点数: {len(pcd.points)}")
                print(f"  处理成功")
                
            except Exception as e:
                print(f"  处理失败: {e}")
                continue
        
        if len(point_clouds) == 0:
            print("没有成功处理的点云")
            return
        
        # 使用 ICP 进行点云配准和融合
        print(f"\n正在使用 ICP 配准和融合 {len(point_clouds)} 个点云...")
        
        # 以第一个点云为基准
        fused_pcd = point_clouds[0]
        
        # 对剩余的点云进行 ICP 配准
        for i, source_pcd in enumerate(point_clouds[1:]):
            print(f"\n配准点云 {i+2}/{len(point_clouds)}...")
            
            # 使用 ICP 配准
            registered_pcd, transformation = self.run_icp_registration(source_pcd, fused_pcd)
            
            # 添加配准后的点云
            fused_pcd += registered_pcd
        
        # 预处理：下采样
        print(f"\n原始点云点数: {len(fused_pcd.points)}")
        fused_pcd_down = fused_pcd.voxel_down_sample(voxel_size=0.0005)
        print(f"下采样后点数: {len(fused_pcd_down.points)}")
        
        # 显示结果
        print("\n显示结果...")
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        
        o3d.visualization.draw_geometries([fused_pcd_down, axis], 
                                          window_name="Fused Point Cloud (with ICP)",
                                          width=800, height=600)

        # 保存结果
        save_point_cloud = input("\n是否保存融合后的点云文件? (y/n): ").strip().lower()
        if save_point_cloud == 'y':
            save_path = "fused_result_icp.ply"
            o3d.io.write_point_cloud(save_path, fused_pcd)
            print(f"点云已保存为: {save_path}")
        else:
            print("跳过保存点云文件")


# ================== 主函数 ==================

def main():
    """
    主函数
    """
    try:
        if len(sys.argv) > 1:
            data_dir = sys.argv[1]
        else:
            data_dir = "data"

        # 初始化：设定只保留 0.0米 到 0.6米 范围内的物体
        fusion = AutoPointCloudFusionWithICP(data_dir=data_dir, max_depth=0.6, min_depth=0.0)
        
        # 运行融合程序
        fusion.run()
        
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
