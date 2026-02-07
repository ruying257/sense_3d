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
        # D405 内参
        self.fx = 434.4764709
        self.fy = 433.43786621
        self.cx = 320.6335449
        self.cy = 243.388244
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
        """
        # 1. 几何 ICP (Point-to-Plane)
        # 阈值设为 1cm，进行粗对齐
        result_icp = o3d.pipelines.registration.registration_icp(
            source, target, 0.01, init_transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane())
        
        curr_trans = result_icp.transformation
        
        # 2. 彩色 ICP (Colored ICP) - 关键！
        # 阈值设为 5mm，利用纹理进行微调，防止在光滑表面滑动
        # 彩色 ICP 需要点云有颜色，且需要更严格的梯度
        result_colored = o3d.pipelines.registration.registration_colored_icp(
            source, target, 0.005, curr_trans,
            o3d.pipelines.registration.TransformationEstimationForColoredICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=60)
        )
        
        return result_colored.transformation

    def run(self):
        print("=== 高级融合流程 (TSDF + Colored ICP + 轨迹可视化) ===")
        
        # 1. 获取文件列表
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
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=0.001, 
            sdf_trunc=0.005, 
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )

        # 3. 顺序配准与融合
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
                global_pcd.transform(final_pose)
            else:
                # 配准 Source 到 Target
                print(f"  正在配准第 {i} 帧...")
                final_pose = self.pairwise_registration(pcd_curr, global_pcd, T_base_cam_raw)
                
                # 变换当前点云并合并
                pcd_curr_transformed = pcd_curr.transform(final_pose)
                global_pcd += pcd_curr_transformed
                global_pcd = global_pcd.voxel_down_sample(0.002)

            # === 新增：保存每一帧的最终位姿 ===
            global_poses.append(final_pose)

            # === 核心步骤：TSDF 积分 ===
            volume.integrate(rgbd, self.intrinsic, np.linalg.inv(final_pose))
            print(f"  第 {i} 帧已融合到 TSDF")

        # 4. 提取 Mesh
        print("正在提取最终表面...")
        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        
        # 也可以转回点云
        try:
            fused_pcd = mesh.sample_points_uniformly(number_of_points=100000)
        except AttributeError:
             # 兼容旧版本 Open3D
            fused_pcd = mesh.sample_points_uniform(number_of_points=100000)

        # =========================================================
        # === 新增：生成轨迹可视化 (坐标轴) ===
        # =========================================================
        print("\n正在生成轨迹可视化...")
        geometries_to_render = [mesh] # 放入最终模型
        
        # 1. 添加世界坐标系原点 (大号坐标轴)
        # Red=X, Green=Y, Blue=Z
        world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.15, origin=[0, 0, 0])
        geometries_to_render.append(world_frame)
        
        # 2. 添加每一帧的相机位姿 (小号坐标轴)
        for idx, pose in enumerate(global_poses):
            # 创建小坐标轴 (size=0.03 即 3cm)
            cam_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.03, origin=[0, 0, 0])
            
            # 将坐标轴变换到相机位置
            cam_frame.transform(pose)
            
            # 可选：如果你想把前几帧和后几帧区分开，可以给坐标轴涂色
            # 这里默认保持 RGB 颜色以区分方向
            geometries_to_render.append(cam_frame)
            
            print(f"  已添加第 {idx} 帧相机坐标系")

        print("\n显示结果...")
        print("  - 粗大的坐标轴: 世界坐标系原点 (Base)")
        print("  - 细小的坐标轴: 每一帧相机的位置")
        
        o3d.visualization.draw_geometries(geometries_to_render, 
                                          window_name="Fusion Result with Trajectory", 
                                          width=800, height=600)
        
        save = input("保存结果? (y/n): ")
        if save == 'y':
            o3d.io.write_triangle_mesh("fused_mesh.ply", mesh)
            print("模型已保存。")

# 主程序入口
if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    fusion = AutoPointCloudFusionOptimized(data_dir=data_dir)
    fusion.run()