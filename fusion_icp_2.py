import open3d as o3d
import numpy as np
import cv2
import os
import yaml
import sys

class AutoPointCloudFusionOptimized:
    def __init__(self, data_dir="data", max_depth=0.6, min_depth=0.0):
        self.width = 640
        self.height = 480
        # D405 内参（2.7更新）
        self.fx = 397.19878393159348
        self.fy = 398.50669343385761
        self.cx = 326.55217981499806
        self.cy = 241.09946937688389
        self.depth_scale = 10000.0 
        self.max_depth = max_depth
        self.min_depth = min_depth
        
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.fx, self.fy, self.cx, self.cy
        )
        self.data_dir = data_dir

    def get_transform_matrix(self, x, y, z, rx, ry, rz):
        r_vec = np.array([rx, ry, rz], dtype=np.float64)
        R_matrix, _ = cv2.Rodrigues(r_vec)
        T = np.identity(4)
        T[0:3, 0:3] = R_matrix
        T[0:3, 3] = [x, y, z]
        return T

    def load_pose_from_yaml(self, pose_path):
        with open(pose_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            return data['pose']

    def preprocess_point_cloud(self, pcd, voxel_size=0.0005):
        """
        预处理：下采样 + 离群点去除
        """
        # 1. 下采样
        pcd_down = pcd.voxel_down_sample(voxel_size)
        
        # 2. 估计法线 (ICP 需要)
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
        
        # 3. 统计滤波去噪 (关键：去除飞点，防止ICP被边缘拉偏)
        cl, ind = pcd_down.remove_statistical_outlier(nb_neighbors=40, std_ratio=1.6)
        pcd_filtered = pcd_down.select_by_index(ind)
        
        return pcd_filtered

    def load_rgbd_and_pose(self, rgb_path, depth_path, pose_path):
        # 读取 RGB
        rgb_img = cv2.imread(rgb_path)
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        
        # 读取 Depth
        depth_data = np.load(depth_path)
        depth_data = depth_data.astype(np.float32)
        
        # 深度截断掩码
        depth_in_meters = depth_data / self.depth_scale
        valid_mask = (depth_in_meters > self.min_depth) & (depth_in_meters < self.max_depth)
        depth_data[~valid_mask] = 0
        
        # 创建 RGBD (TSDF 需要 RGBD 图像而不是 PointCloud)
        o3d_rgb = o3d.geometry.Image(rgb_img)
        o3d_depth = o3d.geometry.Image(depth_data)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_rgb, o3d_depth, 
            depth_scale=self.depth_scale, 
            depth_trunc=10.0, # 这里给大点，因为已经手动mask了
            convert_rgb_to_intensity=False
        )
        
        # 读取位姿并转换为 4x4 矩阵
        pose_vec = self.load_pose_from_yaml(pose_path)
        extrinsic = self.get_transform_matrix(*pose_vec) # T_base_cam
        
        return rgbd, extrinsic

    def pairwise_registration(self, source, target, init_transformation):
        """
        两步配准策略：几何 ICP (粗) -> 彩色 ICP (精)
        增加颜色信息检查和完善错误处理
        """
        # 检查点云是否有颜色信息
        has_source_color = source.has_colors()
        has_target_color = target.has_colors()
        
        if not has_source_color:
            print("  [警告] 源点云缺少颜色信息")
        if not has_target_color:
            print("  [警告] 目标点云缺少颜色信息")
        
        try:
            # 1. 几何 ICP (Point-to-Plane) - 粗对齐
            # 增大阈值提高鲁棒性
            result_icp = o3d.pipelines.registration.registration_icp(
                source, target, 0.01, init_transformation,  # 阈值从0.01增加到0.02
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
            )
            
            curr_trans = result_icp.transformation
            
            # 2. 仅当两个点云都有颜色时尝试彩色ICP
            if has_source_color and has_target_color:
                try:
                    # 增大彩色ICP的阈值和放宽收敛条件
                    result_colored = o3d.pipelines.registration.registration_colored_icp(
                        source, target, 0.005, curr_trans,  # 阈值从0.005增加到0.015
                        o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(
                            relative_fitness=1e-4, relative_rmse=1e-4, max_iteration=40
                        )
                    )
                    return result_colored.transformation
                except RuntimeError as e:
                    print(f"  [警告] 彩色ICP失败: {e}")
                    print("  使用几何ICP结果作为备选")
            else:
                print("  跳过彩色ICP，仅使用几何ICP")
            
            # 使用几何ICP结果
            return curr_trans
            
        except RuntimeError as e:
            print(f"  [错误] 几何ICP失败: {e}")
            print("  使用初始位姿猜测")
            return init_transformation

    def run(self):
        print("=== 高级融合流程 (TSDF + Colored ICP) ===")
        
        # 1. 获取文件列表 (逻辑同前，简略)
        pose_files = sorted([f for f in os.listdir(os.path.join(self.data_dir, "pose")) if f.endswith(".yaml")])
        data_files = []
        for pose_file in pose_files:
            idx = pose_file.split("_")[1].split(".")[0]
            rgb = os.path.join(self.data_dir, "color", f"color{idx}.png")
            dpt = os.path.join(self.data_dir, "depth_raw", f"depth_raw_{idx}.npy")
            pose = os.path.join(self.data_dir, "pose", pose_file)
            if os.path.exists(rgb): data_files.append((rgb, dpt, pose))
            
        if not data_files: return

        # 2. 初始化全局 TSDF Volume
        # voxel_length 决定了重建的细腻程度，0.002 = 2mm
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=0.001, 
            sdf_trunc=0.005, # 截断距离，一般设为 5*voxel_length
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )

        # 3. 顺序配准与融合
        # 为了简单，我们维护一个全局累积点云用于配准，同时维护 TSDF 用于融合
        global_pcd = o3d.geometry.PointCloud()
        global_poses = [] # 存储修正后的绝对位姿 T_base_cam
        
        print(f"开始处理 {len(data_files)} 帧数据...")

        for i, (rgb_path, depth_path, pose_path) in enumerate(data_files):
            # 加载原始 RGBD 和 机械臂读数的位姿
            rgbd, T_base_cam_raw = self.load_rgbd_and_pose(rgb_path, depth_path, pose_path)
            
            # 生成临时点云用于配准
            pcd_curr = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intrinsic)
            pcd_curr = self.preprocess_point_cloud(pcd_curr) # 去噪
            
            # 如果是第一帧
            if i == 0:
                final_pose = T_base_cam_raw
                global_pcd = pcd_curr
                # 将第一帧转换到世界坐标系
                global_pcd.transform(final_pose)
            else:
                # 初始猜测：直接使用机械臂读数
                # 这里的变换逻辑：Target=Accumulated_Cloud, Source=Current_Cloud_in_Camera_Frame
                # 我们希望找到 T_base_cam_refined
                
                # 先把 Source 转换到机械臂认为的基座坐标系，作为一个“大概位置”
                # 注意：这里我们做 Source 到 Target 的配准
                # Source: 当前帧 (在相机坐标系)
                # Target: 全局点云 (在基座坐标系)
                # Init: 机械臂读数 T_base_cam_raw
                
                print(f"  正在配准第 {i} 帧...")
                final_pose = self.pairwise_registration(pcd_curr, global_pcd, T_base_cam_raw)
                
                # 变换当前点云并合并到全局点云用于下一帧配准
                pcd_curr_transformed = pcd_curr.transform(final_pose)
                global_pcd += pcd_curr_transformed
                # 定期下采样防止全局点云过大
                global_pcd = global_pcd.voxel_down_sample(0.002)

            # === 核心步骤：TSDF 积分 ===
            # TSDF 需要传入 RGBD 和 外参（Camera 到 World 的变换的逆？不，Open3D integrate 需要 Extrinsic: World-to-Camera 还是 Camera-to-World?
            # 查阅文档：Open3D TSDF integrate 函数接收的是 "extrinsic"，即 T_camera_to_world 的逆矩阵 (World-to-Camera)。
            # 我们的 final_pose 是 T_base_cam (Camera to Base/World)。
            # 所以需要求逆。
            
            volume.integrate(rgbd, self.intrinsic, np.linalg.inv(final_pose))
            print(f"  第 {i} 帧已融合到 TSDF")

        # 4. 提取 Mesh 或 PointCloud
        print("正在提取最终表面...")
        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()

        # 也可以转回点云
        fused_pcd = mesh.sample_points_uniformly(number_of_points=100000) # 采样出均匀点云

        print("\n显示结果...")
        
        # 创建世界坐标系（轴长0.1米）
        coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        
        # 同时显示网格和坐标系
        o3d.visualization.draw_geometries([mesh, coordinate_frame], window_name="TSDF Fused Mesh", width=800, height=600)
        
        save = input("保存结果? (y/n): ")
        if save == 'y':
            o3d.io.write_triangle_mesh("fused_mesh.ply", mesh)
            o3d.io.write_point_cloud("fused_pcd_tsdf.ply", fused_pcd)

# 主程序入口需要根据你的文件名修改
if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    fusion = AutoPointCloudFusionOptimized(data_dir=data_dir)
    fusion.run()