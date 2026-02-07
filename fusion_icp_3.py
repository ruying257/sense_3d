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
        # self.fx = 434.4764709
        # self.fy = 433.43786621
        # self.cx = 320.6335449
        # self.cy = 243.388244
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

    def preprocess_point_cloud(self, pcd, voxel_size=0.001):
        """
        预处理：下采样 + 离群点去除
        优化参数以提高鲁棒性
        """
        # 1. 下采样 - 使用更大的体素大小，减少点云密度和噪声影响
        pcd_down = pcd.voxel_down_sample(voxel_size)
        
        # 2. 估计法线 (ICP 需要)
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3, max_nn=20))  # 增加半径，减少邻居数
        
        # 3. 统计滤波去噪 - 使用更宽松的参数，避免过度去除有效点
        cl, ind = pcd_down.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)  # 减少邻居数，增加标准差阈值
        pcd_filtered = pcd_down.select_by_index(ind)
        
        print(f"  预处理完成: {len(pcd.points)} -> {len(pcd_filtered.points)} 点")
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
        多阶段配准策略：几何 ICP (粗) -> 彩色 ICP (精)
        增加多重备选方案和更强的错误处理
        """
        # 1. 首先尝试使用Point-to-Plane ICP（最稳健的几何方法）
        result_icp = None
        try:
            result_icp = o3d.pipelines.registration.registration_icp(
                source, target, 0.03, init_transformation,  # 进一步增加阈值到0.03
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
            )
            print(f"  几何ICP完成，RMSE: {result_icp.inlier_rmse:.6f}")
        except Exception as e:
            print(f"  [警告] 几何ICP失败: {e}")
            return init_transformation
        
        # 2. 只有当几何ICP结果合理时，才尝试彩色ICP
        if result_icp.inlier_rmse < 0.05:  # 确保几何ICP结果合理
            try:
                # 使用更宽松的彩色ICP参数
                result_colored = o3d.pipelines.registration.registration_colored_icp(
                    source, target, 0.02, result_icp.transformation,  # 阈值增加到0.02
                    o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(
                        relative_fitness=1e-4, relative_rmse=1e-4, max_iteration=20  # 进一步放宽条件
                    )
                )
                print(f"  彩色ICP完成，RMSE: {result_colored.inlier_rmse:.6f}")
                return result_colored.transformation
            except RuntimeError as e:
                print(f"  [警告] 彩色ICP失败: {e}")
                print("  使用几何ICP结果作为备选方案")
        else:
            print(f"  [警告] 几何ICP结果RMSE过高({result_icp.inlier_rmse:.6f})，跳过彩色ICP")
        
        # 3. 最终回退方案：使用几何ICP结果或初始猜测
        if result_icp and hasattr(result_icp, 'transformation'):
            return result_icp.transformation
        else:
            print("  [错误] 所有配准尝试失败，使用初始猜测")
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
            pcd_curr = self.preprocess_point_cloud(pcd_curr, voxel_size=0.001) # 使用更大的体素大小，减少点云密度
            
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
                print(f"  当前全局点云点数: {len(global_pcd.points)}")
                
                # 优化全局点云：当点云过大时，使用更稀疏的下采样
                if len(global_pcd.points) > 50000:
                    print("  全局点云过大，使用更稀疏的下采样")
                    target_pcd = global_pcd.voxel_down_sample(0.003)  # 更稀疏的下采样
                else:
                    target_pcd = global_pcd
                
                final_pose = self.pairwise_registration(pcd_curr, target_pcd, T_base_cam_raw)
                
                # 变换当前点云并合并到全局点云用于下一帧配准
                pcd_curr_transformed = pcd_curr.transform(final_pose)
                global_pcd += pcd_curr_transformed
                
                # 定期下采样防止全局点云过大，根据点云大小动态调整下采样参数
                if len(global_pcd.points) > 30000:
                    global_pcd = global_pcd.voxel_down_sample(0.002)  # 常规下采样
                elif len(global_pcd.points) > 100000:
                    global_pcd = global_pcd.voxel_down_sample(0.004)  # 更稀疏的下采样
                
                print(f"  合并后全局点云点数: {len(global_pcd.points)}")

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

        # # ==============================================================
        # # [修改] 第一步：先切掉不需要的区域 (ROI裁剪)
        # # ==============================================================
        # print("正在进行区域裁剪...")
        
        # # 定义保留区域的坐标范围 [min_x, min_y, min_z], [max_x, max_y, max_z]
        # # 根据你的截图判断：
        # # 杂物在左下角（靠近原点），物体在右上角（远离原点）
        # # 这里假设你要切掉 X 或 Y 比较小的区域，或者 Z 比较低的区域
        
        # # 【重要】请根据左下角坐标轴的实际读数调整下面的数值！
        # # 假设物体悬空，Z轴高度大于 0.1米 (10cm)
        # min_bound = np.array([-1.0, -1.0,  0.1]) # Z > 0.1 才保留
        # max_bound = np.array([ 2.0,  2.0,  2.0]) # 上限给大一点
        
        # # 创建裁剪框
        # bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
        # mesh = mesh.crop(bbox)

        # # ==============================================================
        # # 第二步：去除剩余的飞点 (连通域分析)
        # # ==============================================================
        # print(f"正在去除飞点 (原始三角形数: {len(mesh.triangles)})...")
        
        # # 1. 分析连通域：将网格分成一个个独立的“岛屿”
        # # triangle_clusters: 每个三角形属于哪个岛屿的索引
        # # cluster_n_triangles: 每个岛屿包含多少个三角形
        # # cluster_area: 每个岛屿的表面积
        # triangle_clusters, cluster_n_triangles, cluster_area = (
        #     mesh.cluster_connected_triangles())
        
        # triangle_clusters = np.asarray(triangle_clusters)
        # cluster_n_triangles = np.asarray(cluster_n_triangles)
        
        # # 2. 找到包含三角形数量最多的那个岛屿（即主体）
        # largest_cluster_idx = cluster_n_triangles.argmax()
        
        # # 3. 创建掩码：只保留属于最大岛屿的三角形
        # # 逻辑：如果三角形的岛屿索引 == 最大岛屿索引，则保留
        # triangles_to_keep = triangle_clusters == largest_cluster_idx
        
        # # 4. 执行删除
        # mesh.remove_triangles_by_mask(triangles_to_keep)
        # mesh.remove_unreferenced_vertices() # 清理无用的顶点
        
        # print(f"去除完成 (剩余三角形数: {len(mesh.triangles)})")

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