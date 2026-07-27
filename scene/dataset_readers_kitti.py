#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import copy
import os
import pickle
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB, RGB2SH
from scene.gaussian_model import BasicPointCloud
from tqdm import trange
from utils.general_utils import PILtoTorch
from tqdm import tqdm
import cv2
from utils.general_utils import sample_on_aabb_surface, get_OccGrid
from utils.segmentation_utils import get_panoptic_id
import torch
from utils.feature_extractor import extract_and_save_features
from utils.image_utils import get_robust_pca
from utils.refs import SEG_ID2NAME, SEG_NAME2ID, DYNAMIC_OBJECT_ID, STATIC_OBJECT_ID, VEHICLE_ID, FLAT_ID, THING
from pyrotation.conversion import matrix_from_quaternion
import pycocotools.mask as mask_util
import open3d as o3d

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    # for waymo
    sky_mask: np.array = None
    depth_map: np.array = None
    time: float = None
    semantic_mask: np.array = None
    instance_mask: np.array = None
    sam_mask: np.array = None
    dynamic_mask: np.array = None
    feat_map: np.array = None
    # grouping
    objects: np.array = None
    # 
    intrinsic: np.array = None
    c2w: np.array = None
    gt_bboxes: list = None
    dynamic_mask_seman: np.array = None
    vehicle_points: np.array = None
    vehicle_colors: np.array = None
    clip_id: int = None

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    # for waymo
    full_cameras:list
    bg_point_cloud: BasicPointCloud = None
    ply_path: str = None
    bg_ply_path: str = None
    cam_frustum_aabb: np.array = None
    num_panoptic_objects: int = 0
    panoptic_id_to_idx: dict = None
    panoptic_object_ids: list = None
    occ_grid: np.array = None
    dynamic_point_cloud: BasicPointCloud = None
    road_pcd: BasicPointCloud = None
    sky_pcd: BasicPointCloud = None
    vehicle_pcd_dict: dict = None
    static_vehicle_pcd: BasicPointCloud = None
    vehicle_init_pose_dict: dict = None
    vehicle_pcd: BasicPointCloud = None


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    
    green_color = [0, 255, 0]  # [N,3] array
    rgb = np.array([green_color for _ in range(xyz.shape[0])]) if rgb is None else rgb

    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)
    
    
def visualize_point_clouds(curr_vehicle_points, curr_vehicle_colors=None):
    #  Convert curr_vehicle_points to Open3D point cloud
    curr_pcd = o3d.geometry.PointCloud()
    curr_pcd.points = o3d.utility.Vector3dVector(curr_vehicle_points)
    if curr_vehicle_colors is not None:
        curr_pcd.colors = o3d.utility.Vector3dVector(curr_vehicle_colors)
    # Visualize the point clouds
    o3d.visualization.draw_geometries([curr_pcd])
    return


def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def constructCameras_kitti(frames_list, white_background, mapper = {},
                           load_intrinsic=False, load_c2w=False, start_time = 50, original_start_time = 0):
    cam_infos = []
    for idx, frame in enumerate(frames_list):
        # current frame time
        time = mapper[frame["time"]]
        # ------------------
        # load c2w
        # ------------------
        # NeRF 'transform_matrix' is a camera-to-world transform
        c2w = np.array(frame["transform_matrix"])
        # change from OpenGL/Blender camera axes (Y up, Z back) to OpenCV/COLMAP (Y down, Z forward)
        #c2w[:3, 1:3] *= -1
        # get the world-to-camera transform and set R, T
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
        T = w2c[:3, 3]
        # ------------------
        # load image
        # ------------------
        cam_name = image_path = frame['file_path']
        image_name = Path(cam_name).stem
        image = Image.open(image_path)
        im_data = np.array(image.convert("RGBA"))
        bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])
        norm_data = im_data / 255.0
        arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
        image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
        load_size = frame["load_size"]
        #image = PILtoTorch(image, load_size) #(800,800))
        # resize to load_size
        image = image.resize(load_size, Image.BILINEAR)
        # save pil image
        # image.save(os.path.join("debug", image_name + ".png"))
        # ------------------
        # load depth-map
        # ------------------
        depth_map = frame.get('depth_map', None)
        
        # # visualize depth map with rgb
        # mask = depth_map > 0
        # # normalize depth map to [0, 255]
        # depth_map = (depth_map - np.min(depth_map)) / (np.max(depth_map) - np.min(depth_map)) * 255
        # np_depth_map = cv2.applyColorMap(cv2.convertScaleAbs(depth_map, alpha=1.0), cv2.COLORMAP_JET)
        # # mask empty depth map: depth_map(h,w) , np_depth_map(h,w,3)
        # np_depth_map[~mask] = [255, 255, 255]
        # depth_map_colored = Image.fromarray(np_depth_map)
        # #image_depth = Image.blend(image, depth_map_colored, 0.5)
        # image_np = np.array(image)
        # image_np[mask] = np_depth_map[mask]
        # image_depth = Image.fromarray(image_np)
        # image_depth.save(os.path.join("exp/debug-0", image_name + "_depth.png"))
        # depth_map_colored.save(os.path.join("exp/debug-0", image_name + "_depth_colored.png"))
        
        # ------------------
        # load sky-mask
        # ------------------
        sky_mask_path, sky_mask = frame["sky_mask_path"], None
        if sky_mask_path is not None:
            sky_mask = Image.open(sky_mask_path)
            sky_mask = sky_mask.resize(load_size, Image.BILINEAR)
        # ------------------
        # load intrinsic
        # ------------------
        intrinsic = frame["intrinsic"]
        fx, fy, cx, cy = intrinsic[0,0], intrinsic[1,1], intrinsic[0,2], intrinsic[1,2]
        # get fov
        fovx = focal2fov(fx, image.size[0])
        fovy = focal2fov(fy, image.size[1])
        FovY = fovy
        FovX = fovx

        semantic_mask = frame["semantic_mask"]
        instance_mask = frame["instance_mask"]
        dynamic_mask_seman = frame['dynamic_mask']

        # ------------------
        # load sam mask
        # ------------------
        sam_mask_path, sam_mask = frame["sam_mask_path"], None
        if sam_mask_path is not None:
            sam_mask = Image.open(sam_mask_path)
            sam_mask = sam_mask.resize(load_size, Image.NEAREST)
            # to numpy
            #sam_mask = np.array(sam_mask) #.unsqueeze(-1)

        # ------------------
        # load dynamic mask
        # ------------------
        dynamic_mask_path, dynamic_mask = frame["dynamic_mask_path"], None
        if dynamic_mask_path is not None:
            dynamic_mask = Image.open(dynamic_mask_path)
            dynamic_mask = dynamic_mask.resize(load_size, Image.NEAREST)
            # to numpy
            #dynamic_mask = np.array(dynamic_mask) #.unsqueeze(-1)

        # ------------------
        # NO load feat map
        # ------------------
        feat_map_path, feat_map = frame["feat_map_path"], None

        cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                        image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1],
                        # for waymo
                        sky_mask=sky_mask, depth_map=depth_map, time=time,
                        semantic_mask=semantic_mask, instance_mask=instance_mask, 
                        sam_mask=sam_mask, 
                        dynamic_mask=dynamic_mask, 
                        feat_map=feat_map, # [640,960,3]
                        intrinsic=intrinsic if load_intrinsic else None,
                        c2w=c2w if load_c2w else None,
                        gt_bboxes=frame['gt_bboxes'],
                        dynamic_mask_seman=dynamic_mask_seman,
                        vehicle_points = frame["vehicle_points"],
                        vehicle_colors = frame["vehicle_colors"],
                        clip_id = frame['clip_id']
                         ))
            
    return cam_infos


def readKittiInfo(path, white_background, eval, extension=".png", use_bg_gs=False, 
                  load_sky_mask = False, load_panoptic_mask = True, load_sam_mask = False,load_dynamic_mask = False,
                  load_feat_map = False,
                  load_intrinsic = False, load_c2w = False,
                  start_time = 0, end_time = -1, num_pts = 5000, 
                  save_occ_grid = False, occ_voxel_size = 0.4, recompute_occ_grid=True,
                  stride = 10 , original_start_time = 0, split_dynamic=True, args=None
                  ):
    load_dynamic_mask = False
    ORIGINAL_SIZE = [[375, 1242], [375, 1242], [375, 1242], [375, 1242]]
    OPENCV2DATASET = np.array(
        [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
    ) # TODO NOT SURE YET
    kitti2vkitti = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
    load_size = [375, 1242]
    # modified from emer-nerf
    data_root = path
    scene_id = f"{args.scene_id:04d}"
    kitti_scene_no = int(scene_id)
    tracking_path = data_root  # check
    calibration_path = os.path.join(os.path.join(tracking_path, "calib"), scene_id + ".txt")
    oxts_path_tracking = os.path.join(os.path.join(tracking_path, "oxts"), scene_id + ".txt")
    tracklet_path = os.path.join(os.path.join(tracking_path, "label_02"), scene_id + ".txt")

    from scene.mars_kitti_dataparser import tracking_calib_from_txt, get_poses_calibration, invert_transformation, get_camera_poses_tracking, get_scene_images_tracking, get_obj_pose_tracking
    tracking_calibration = tracking_calib_from_txt(calibration_path)
    # focal_X = tracking_calibration["P2"][0, 0]
    # focal_Y = tracking_calibration["P2"][1, 1]
    
    image_folder = os.path.join(data_root, "image_02", scene_id)
    basedir = image_folder
    poses_imu_w_tracking, _, _ = get_poses_calibration(basedir, oxts_path_tracking)  # (n_frames, 4, 4) imu pose

    tr_imu2velo = tracking_calibration["Tr_imu2velo"]
    tr_velo2imu = invert_transformation(tr_imu2velo[:3, :3], tr_imu2velo[:3, 3])
    poses_velo_w_tracking = np.matmul(poses_imu_w_tracking, tr_velo2imu)  # (n_frames, 4, 4) velodyne pose


    num_seqs = len(os.listdir(image_folder))
    start_time = start_time
    if end_time == -1:
        end_time = int(num_seqs)
    else:
        end_time += 1
    # reconstruct each clip separately (no merge)
    original_start_time = start_time
    camera_list = [2, 3]
    truncated_min_range, truncated_max_range = -2, 100
    cam_frustum_range = [0.01, 100]
    # set img_list
    load_sky_mask = load_sky_mask
    load_panoptic_mask = load_panoptic_mask
    load_sam_mask = load_sam_mask
    load_dynamic_mask = load_dynamic_mask
    load_feat_map = load_feat_map
    load_lidar, load_depthmap = True, True
    load_clip = args.clip_length > 0

    online_load = True

    if online_load:
        
        for cam_i in camera_list:
            transformation = np.eye(4)
            projection = tracking_calibration["P" + str(cam_i)]  # rectified camera coordinate system -> image
            K_inv = np.linalg.inv(projection[:3, :3])
            R_t = projection[:3, 3]

            t_crect2c = np.matmul(K_inv, R_t)
            # t_crect2c = 1./projection[[0, 1, 2],[0, 1, 2]] * projection[:, 3]
            transformation[:3, 3] = t_crect2c
            tracking_calibration["Tr_camrect2cam0" + str(cam_i)] = transformation

        sequ_frames = [start_time, end_time-1]

        cam_poses_tracking = get_camera_poses_tracking(
            poses_velo_w_tracking, tracking_calibration, sequ_frames, kitti_scene_no
        )
        # cam_poses_tracking[..., :3, 3] *= self.scale_factor

        # Orients and centers the poses
        oriented = torch.from_numpy(np.array(cam_poses_tracking).astype(np.float32))  # (n_frames, 4, 4)

        # row = torch.tensor([0, 0, 0, 1], dtype=torch.float32)
        # zeros = torch.zeros(oriented.shape[0], 1, 4)
        # oriented = torch.cat([oriented, zeros], dim=1)
        # oriented[:, -1] = row  # (n_frames, 4, 4)
        # transform_matrix = torch.cat([transform_matrix, row[None, :]], dim=0)  # (4, 4)
        transform_matrix = torch.eye(4)
        cam_poses_tracking = oriented.numpy()
        transform_matrix = transform_matrix.numpy()

        # Get Object poses
        visible_objects_, objects_meta_ = get_obj_pose_tracking(
            tracklet_path, poses_imu_w_tracking, tracking_calibration, sequ_frames, transform_matrix
        )

        # # Align Axis with vkitti axis TODO KEEP THIS?
        # cam_poses_tracking = np.matmul(kitti2vkitti, cam_poses_tracking).astype(np.float32)
        visible_objects_[:, :, [9]] *= -1
        # visible_objects_[:, :, [7, 8, 9]] = visible_objects_[:, :, [7, 9, 8]]

        
        img_filepaths = []
        dynamic_mask_filepaths, sky_mask_filepaths = [], []
        semantic_mask_filepaths, instance_mask_filepaths = [], []
        semantic_masks, instance_masks = [], []
        thing_masks = []
        sam_mask_filepaths = []
        feat_map_filepaths = []
        lidar_filepaths = []
        vehicle_points_dict = {}
        vehicle_colors_dict = {}
        vehicle_init_pose_dict = {}
        vehicle_previous_pose_dict = {}
        gt_bboxes_list = []
        dynamic_mask_seman_list = []
        for t in range(start_time, end_time):
            for cam_idx in camera_list:
                img_filepaths.append(os.path.join(data_root, f"image_{cam_idx:02d}", scene_id, f"{t:06d}.png"))
            lidar_filepaths.append(os.path.join(data_root, "velodyne", scene_id, f"{t:06d}.bin"))

        img_filepaths = np.array(img_filepaths)
        dynamic_mask_filepaths = np.array(dynamic_mask_filepaths)
        sky_mask_filepaths = np.array(sky_mask_filepaths)
        lidar_filepaths = np.array(lidar_filepaths)
        semantic_mask_filepaths = np.array(semantic_mask_filepaths)
        instance_mask_filepaths = np.array(instance_mask_filepaths)
        sam_mask_filepaths = np.array(sam_mask_filepaths)
        feat_map_filepaths = np.array(feat_map_filepaths)
        # ------------------
        # construct timestamps
        # ------------------
        # original_start_time = 0
        idx_list = range(original_start_time, end_time)
        # map time to [0,1]
        timestamp_mapper = {}
        time_line = [i for i in idx_list]
        time_length = end_time - original_start_time - 1
        for index, time in enumerate(time_line):
            timestamp_mapper[time] = (time-original_start_time)/time_length
        max_time = max(timestamp_mapper.values())
        # ------------------
        # load poses: intrinsic, c2w, l2w
        # ------------------
        _intrinsics = {}
        # cam_to_egos = {}

        for cam_i in camera_list:
            _intrinsics[cam_i] = tracking_calibration["P" + str(cam_i)][:3, :3]
            # cam_to_ego = tracking_calibration["Tr_camrect2cam0"+ str(cam_i)] @ tracking_calibration["Tr_cam2camrect"] @ tracking_calibration["Tr_velo2cam"]
            # cam_to_egos[cam_i] = cam_poses_tracking
            # # cam_to_egos.append(cam_to_ego @ OPENCV2DATASET) # opencv_cam -> waymo_cam -> waymo_ego

        # LOAD TRACKING RESULT
        if not args.load_gt_bbox and not args.load_castrack:
            tracking_results = {}
            tracking_dir = os.path.join(data_root, 'tracking')
            # TODO tracking
            for cam_id in [2]:
                tracking_results[cam_id] = np.load(os.path.join(tracking_dir, f'{scene_id}-view-{cam_id}.pkl'), allow_pickle=True) #[:-1]
            
        
        # compute per-image poses and intrinsics
        cam_to_worlds, ego_to_worlds = [], []
        intrinsics, cam_ids = [], []
        lidar_to_worlds = []
        # ===! for waymo, we simplify timestamps as the time indices
        timestamps, timesteps = [], []
        # we tranform the camera poses w.r.t. the first timestep to make the translation vector of
        # the first ego pose as the origin of the world coordinate system.
        # ego_to_world_start = np.eye(4)
        ego_to_world_start = poses_velo_w_tracking[start_time]
        for t in range(start_time, end_time):
            ego_to_world_current = poses_velo_w_tracking[t]
            # ego to world transformation: cur_ego -> world -> start_ego(world)
            ego_to_world = np.linalg.inv(ego_to_world_start) @ ego_to_world_current
            ego_to_worlds.append(ego_to_world)
            for cam_id in camera_list:
                cam_ids.append(cam_id)
                # transformation:
                # opencv_cam -> waymo_cam -> waymo_cur_ego -> world -> start_ego(world)
                cam2world =  np.linalg.inv(ego_to_world_start) @ cam_poses_tracking[(t-start_time)*len(camera_list)+cam_id-2]
                cam_to_worlds.append(cam2world)
                intrinsics.append(_intrinsics[cam_id])
                # ===! we use time indices as the timestamp for waymo dataset for simplicity
                # ===! we can use the actual timestamps if needed
                # to be improved
                timestamps.append(t - start_time)
                timesteps.append(t - start_time)
            # lidar to world : lidar = ego in waymo
            lidar_to_worlds.append(ego_to_world)
        # convert to numpy arrays
        intrinsics = np.stack(intrinsics, axis=0)
        cam_to_worlds = np.stack(cam_to_worlds, axis=0)
        # cam_to_worlds = np.stack(cam_poses_tracking, axis=0)
        ego_to_worlds = np.stack(ego_to_worlds, axis=0)
        lidar_to_worlds = np.stack(lidar_to_worlds, axis=0)
        cam_ids = np.array(cam_ids)
        timestamps = np.array(timestamps)
        timesteps = np.array(timesteps)
        # ------------------
        # get aabb: c2w --> frunstums --> aabb
        # ------------------
        # compute frustums
        frustums = []
        pix_corners = np.array( # load_size : [h, w]
            [[0,0],[0,load_size[0]],[load_size[1],load_size[0]],[load_size[1],0]]
        )
        for c2w, intri in zip(cam_to_worlds, intrinsics):
            frustum = []
            for cam_extent in cam_frustum_range:
                # pix_corners to cam_corners
                cam_corners = np.linalg.inv(intri) @ np.concatenate(
                    [pix_corners, np.ones((4, 1))], axis=-1
                ).T * cam_extent
                # cam_corners to world_corners
                world_corners = c2w[:3, :3] @ cam_corners + c2w[:3, 3:4]
                # compute frustum
                frustum.append(world_corners)
            frustum = np.stack(frustum, axis=0)
            frustums.append(frustum)
        frustums = np.stack(frustums, axis=0)
        # compute aabb
        aabbs = []
        for frustum in frustums:
            flatten_frustum = frustum.transpose(0,2,1).reshape(-1,3)
            aabb_min = np.min(flatten_frustum, axis=0)
            aabb_max = np.max(flatten_frustum, axis=0)
            aabb = np.stack([aabb_min, aabb_max], axis=0)
            aabbs.append(aabb)
        aabbs = np.stack(aabbs, axis=0).reshape(-1,3)
        aabb = np.stack([np.min(aabbs, axis=0), np.max(aabbs, axis=0)], axis=0)
        print('cam frustum aabb min: ', aabb[0])
        print('cam frustum aabb max: ', aabb[1])
        # ------------------
        # get split: train and test splits from timestamps
        # ------------------
        # mask
        if stride == 1:
            train_mask = (timestamps % 4 == 0)
        elif stride != 0 :
            train_mask = (timestamps % int(stride) != 0) | (timestamps == 0)
        else:
            train_mask = np.ones(len(timestamps), dtype=bool)
        test_mask = ~train_mask
        # mask to index                                                                    
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        full_idx = np.arange(len(timestamps))
        train_timestamps = timestamps[train_mask]
        test_timestamps = timestamps[test_mask]
        # ------------------
        # load points and depth map
        # ------------------
        depth_maps = None
        bg_scale = 2.0 # used to scale fg-aabb
        if True:
            # load lidar points
            # origins, directions, points, ranges, laser_ids = [], [], [], [], []
            points, dynamic_points, dynamic_point_masks = [], [], []
            thing_point_maps = []
            sky_points, vehicle_colors_list, vehicle_points_list = [], [], []
            vehicle_id_transform_dict = {}
            new_id = 0
            shs, dynamic_shs = [], []
            depth_maps = []
            accumulated_num_original_rays = 0
            accumulated_num_rays = 0
            pred_boxes_list = []
            tracklets_ls = []
            if args.load_castrack:
                tracklet_path = os.path.join(data_root, 'castrack', "track_info_castrack.txt")
                print(f'Loading from : {tracklet_path}')
                f = open(tracklet_path, 'r')
                tracklets_str = f.read().splitlines()
                tracklets_str = tracklets_str[1:]
                objects_info = {}
                for tracklet in tracklets_str:
                    tracklet = tracklet.split()
                    # TODO DELETE LATER
                    tracklet.insert(3, '-20')
                    frame_id = int(tracklet[0])
                    track_id = int(tracklet[1])
                    object_class = tracklet[2]
                    
                    if object_class in ['sign', 'misc']:
                        continue
                            
                    if track_id not in objects_info.keys():
                        objects_info[track_id] = dict()
                        objects_info[track_id]['track_id'] = track_id
                        objects_info[track_id]['class'] = object_class
                        objects_info[track_id]['height'] = float(tracklet[4])
                        objects_info[track_id]['width'] = float(tracklet[5])
                        objects_info[track_id]['length'] = float(tracklet[6])
                    else:
                        objects_info[track_id]['height'] = max(objects_info[track_id]['height'], float(tracklet[4]))
                        objects_info[track_id]['width'] = max(objects_info[track_id]['width'], float(tracklet[5]))
                        objects_info[track_id]['length'] = max(objects_info[track_id]['length'], float(tracklet[6]))
                        
                    tr_array = np.concatenate(
                        [np.array(tracklet[:2]).astype(np.float64), np.array([type]), np.array(tracklet[4:]).astype(np.float64)]
                    )
                    tracklets_ls.append(tr_array)
            
                # calculate obj pose in world frame
                # box_info: box_center_x box_center_y box_center_z box_heading
                def make_obj_pose(ego_pose, box_info):
                    import math
                    from utils.general_utils import matrix_to_quaternion
                    tx, ty, tz, heading = box_info
                    c = math.cos(heading)
                    s = math.sin(heading)
                    rotz_matrix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

                    obj_pose_vehicle = np.eye(4)
                    obj_pose_vehicle[:3, :3] = rotz_matrix
                    obj_pose_vehicle[:3, 3] = np.array([tx, ty, tz])
                    obj_pose_world = np.matmul(ego_pose, obj_pose_vehicle)

                    # obj_rotation_vehicle = torch.from_numpy(obj_pose_vehicle[:3, :3]).float().unsqueeze(0)
                    # obj_quaternion_vehicle = matrix_to_quaternion(obj_rotation_vehicle).squeeze(0).numpy()
                    # obj_quaternion_vehicle = obj_quaternion_vehicle / np.linalg.norm(obj_quaternion_vehicle)
                    # obj_position_vehicle = obj_pose_vehicle[:3, 3]
                    # obj_pose_vehicle = np.concatenate([obj_position_vehicle, obj_quaternion_vehicle])

                    # obj_rotation_world = torch.from_numpy(obj_pose_world[:3, :3]).float().unsqueeze(0)
                    # obj_quaternion_world = matrix_to_quaternion(obj_rotation_world).squeeze(0).numpy()
                    # obj_quaternion_world = obj_quaternion_world / np.linalg.norm(obj_quaternion_world)
                    # obj_position_world = obj_pose_world[:3, 3]
                    # obj_pose_world = np.concatenate([obj_position_world, obj_quaternion_world])
                    
                    return obj_pose_vehicle, obj_pose_world

                tracklets_array = np.array(tracklets_ls)
                tracklet_dict = {}
                vehicle_pose_dict = {}
                for i in range(start_time, end_time):
                    tracklet_dict[i] = []
                # Iterate through the tracklets and process object data
                for tracklet in tracklets_array:
                    frame_id = int(tracklet[0])
                    track_id = int(tracklet[1])
                    if start_time <= frame_id < end_time:            
                        ego_pose = ego_to_worlds[frame_id-start_time]
                        obj_pose_vehicle, obj_pose_world = make_obj_pose(ego_pose, tracklet[6:10])
                        obj_info = objects_info[track_id]
                        curr_obj_dict = {'track_id': track_id, 'class': obj_info['class'], 
                                         'size': np.array([obj_info['length'], obj_info['width'], obj_info['height']]), 
                                         'relative_pose': obj_pose_vehicle, 'world_pose': obj_pose_world,
                                         'translation': obj_pose_world[:3, 3], 'rotation': obj_pose_world[:3, :3]}
                        tracklet_dict[frame_id].append(curr_obj_dict)   
                        if track_id in vehicle_pose_dict.keys():
                            vehicle_pose_dict[track_id].append(obj_pose_world)
                        else:
                            vehicle_pose_dict[track_id] = [obj_pose_world]
                for track_id in vehicle_pose_dict:
                    if len(vehicle_pose_dict[track_id]) < 2:
                        dynamic = False
                    else:
                        obj_world_postions = np.array(vehicle_pose_dict[track_id])
                        distance = np.linalg.norm(obj_world_postions[0] - obj_world_postions[-1])
                        dynamic = np.any(np.std(obj_world_postions, axis=0) > 0.5) or distance > 2
                    if not dynamic:
                        objects_info.pop(track_id)

            
            def compute_ground_plane(points, distance_threshold=0.2, ransac_n=3, num_iterations=1000):
                # Create Open3D point cloud
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)

                # Apply RANSAC to fit a plane
                plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                                        ransac_n=ransac_n,
                                                        num_iterations=num_iterations)
                [a, b, c, d] = plane_model
                # print(f"Ground plane equation: {a}x + {b}y + {c}z + {d} = 0")

                # Extract inliers and outliers
                ground_plane = pcd.select_by_index(inliers)
                non_ground = pcd.select_by_index(inliers, invert=True)
                return ground_plane, non_ground, plane_model

            # lidar_info = np.memmap(
            #         lidar_filepaths[0],
            #         dtype=np.float32,
            #         mode="r",
            #     ).reshape(-1, 4)
            # lidar_points = lidar_info[:, :3]
            # # Apply RANSAC
            # ground_plane, non_ground, plane_model = compute_ground_plane(lidar_points)

            # # Separate points above and below the plane
            # [a, b, c, d] = plane_model
            # distances = (a * lidar_points[:, 0] + b * lidar_points[:, 1] + c * lidar_points[:, 2] + d) / np.sqrt(a**2 + b**2 + c**2)
            # above_plane = lidar_points[distances > 0.1]
            # below_plane = lidar_points[distances < -0.1]
            # on_plane = lidar_points[(distances >= -0.1) & (distances <= 0.1)]

            # # Create Open3D point clouds
            # above_plane_pcd = o3d.geometry.PointCloud()
            # above_plane_pcd.points = o3d.utility.Vector3dVector(above_plane)
            # above_plane_pcd.paint_uniform_color([0, 0, 1])  # Blue

            # below_plane_pcd = o3d.geometry.PointCloud()
            # below_plane_pcd.points = o3d.utility.Vector3dVector(below_plane)
            # below_plane_pcd.paint_uniform_color([1, 0, 0])  # Red

            # on_plane_pcd = o3d.geometry.PointCloud()
            # on_plane_pcd.points = o3d.utility.Vector3dVector(on_plane)
            # on_plane_pcd.paint_uniform_color([0, 1, 0])  # Green

            # # Visualize
            # o3d.visualization.draw_geometries([above_plane_pcd, below_plane_pcd, on_plane_pcd])
        

            for t in trange(0, len(lidar_filepaths), desc="loading lidar", dynamic_ncols=True):
                lidar_info = np.memmap(
                    lidar_filepaths[t],
                    dtype=np.float32,
                    mode="r",
                ).reshape(-1, 4)
                original_length = len(lidar_info)
                accumulated_num_original_rays += original_length
                lidar_points = lidar_info[:, :3]
                # select lidar points based on a truncated ego-forward-directional range
                # make sure most of lidar points are within the range of the camera
                valid_mask = lidar_points[:, 0] < truncated_max_range
                valid_mask = valid_mask & (lidar_points[:, 0] > truncated_min_range)
                lidar_points = lidar_points[valid_mask]
                # transform lidar points to world coordinate system
                lidar_points = (
                    lidar_to_worlds[t][:3, :3] @ lidar_points.T
                    + lidar_to_worlds[t][:3, 3:4]
                ).T
                pixel_point_mask_t = {}
                image_points_t = {}
                if load_depthmap:
                    # transform world-lidar to pixel-depth-map
                    rgb_point = np.random.random((len(lidar_points), 3))
                    gt_bboxes = []
                    dynamic_point_mask = np.zeros([lidar_points.shape[0]])
                    thing_point_map = np.zeros([lidar_points.shape[0]])
                    vis_mask = np.zeros([lidar_points.shape[0]])
                    vehicle_moving_mask_full = np.zeros([lidar_points.shape[0]])
                    
                    if args.load_gt_bbox:
                        # The visible_objects array contains the following information for each object:
                        # 0: frame number
                        # 1: camera number
                        # 2: object ID
                        # 3: object type
                        # 4: object length
                        # 5: object height
                        # 6: object width
                        # 7: x coordinate of the object in world coordinates
                        # 8: y coordinate of the object in world coordinates
                        # 9: z coordinate of the object in world coordinates
                        # 10: yaw angle of the object in world coordinates
                        # 11: unused
                        # 12: unused
                        # 13: is_moving flag (1.0 for moving objects, -1.0 for non-moving objects)
                        gt_bbox_origin = visible_objects_[t]
                        def compute_yaw_rotation(yaw_angle):
                            """
                            Compute the rotation matrix for a given yaw angle (in radians).
                            
                            Args:
                                yaw_angle (float): The yaw angle in radians.
                            
                            Returns:
                                np.ndarray: The 3x3 rotation matrix.
                            """
                            cos_psi = np.cos(yaw_angle)
                            sin_psi = np.sin(yaw_angle)

                            # Construct the rotation matrix
                            rotation_matrix = np.array([
                                [cos_psi, -sin_psi, 0],
                                [sin_psi,  cos_psi, 0],
                                [0,        0,       1]
                            ])
                            return rotation_matrix
                        for tracklet in gt_bbox_origin:
                            box = {}
                            box['is_moving'] = tracklet[13] > 0
                            box['gid'] = int(tracklet[2])
                            box['type'] = int(tracklet[3])
                            # _sem2label = {"Misc": -1, "Car": 0, "Van": 0, "Truck": 2, "Tram": 3, "Pedestrian": 4}
                            if box['type'] not in [0, 2, 3] or box['is_moving'] == False:
                                continue
                            box['translation'] = tracklet[7:10]
                            box['size'] = tracklet[[4,6,5]]
                            box['rotation'] = compute_yaw_rotation(tracklet[10])
                            
                            for key in ['translation', 'rotation', 'size']:
                                box[key] = np.array(box[key])
                            trs = np.linalg.inv(ego_to_world_start) @ \
                                np.concatenate([box['translation'], [1]])
                            box['translation'] = trs[:3]
                            box['rotation'] = np.linalg.inv(ego_to_world_start[:3, :3]) @ box['rotation']
                            gt_bboxes.append(box)
                    elif args.load_castrack:
                        tracklet_list = tracklet_dict[t+start_time]
                        for box in tracklet_list:
                            track_id = box['track_id']
                            if track_id not in objects_info.keys():
                                continue
                            box['gid'] = track_id
                            gt_bboxes.append(box)
                    for idx, cam_idx in enumerate(camera_list):
                        if split_dynamic:
                            semantic_mask_pil = Image.open(os.path.join(data_root, "panoptic_image0"+str(cam_idx), scene_id, "semantic_mask", f"{t+start_time:06d}.png"))
                            semantic_mask_pil = semantic_mask_pil.resize(load_size[::-1], Image.NEAREST)
                            semantic_mask = np.array(semantic_mask_pil)
                            instance_mask_pil = Image.open(os.path.join(data_root, "panoptic_image0"+str(cam_idx), scene_id, "instance_mask", f"{t+start_time:06d}.png"))
                            instance_mask_pil = instance_mask_pil.resize(load_size[::-1], Image.NEAREST)
                            instance_mask = np.array(instance_mask_pil)
                            semantic_masks.append(semantic_mask_pil)
                            instance_masks.append(instance_mask_pil)
                            dynamic_mask = np.zeros(load_size)
                            thing_mask = np.zeros(load_size)
                            car_id_mask = np.zeros(load_size)
                            thing_mask[:] = -1
                            for obj_id in STATIC_OBJECT_ID:
                                thing_mask[semantic_mask == obj_id] = THING.STATIC_OBJECT
                            for obj_id in DYNAMIC_OBJECT_ID:
                                thing_mask[semantic_mask == obj_id] = THING.DYNAMIC_OBJECT
                                dynamic_mask[semantic_mask == obj_id] = 1
                            for obj_id in VEHICLE_ID:
                                thing_mask[semantic_mask == obj_id] = THING.VEHICLE
                            for obj_id in FLAT_ID:
                                thing_mask[semantic_mask == obj_id] = THING.ROAD
                            thing_mask[semantic_mask == SEG_NAME2ID['Sky']] = THING.SKY
                        else:
                            thing_mask = np.zeros(load_size)
                            dynamic_mask = np.zeros(load_size)
                        
                        thing_masks.append(thing_mask)
                        
                        image = Image.open(img_filepaths[t*len(camera_list) + idx])
                        image = image.resize(load_size[::-1], Image.NEAREST)
                        image = np.array(image) / 255
                        
                        # world-lidar-pts --> camera-pts : w2c
                        c2w = cam_to_worlds[int(len(camera_list))*t + idx]
                        w2c = np.linalg.inv(c2w)
                        cam_points = (
                            w2c[:3, :3] @ lidar_points.T
                            + w2c[:3, 3:4]
                        ).T
                        # camera-pts --> pixel-pts : intrinsic @ (x,y,z) = (u,v,1)*z
                        pixel_points = (
                            intrinsics[int(len(camera_list))*t + idx] @ cam_points.T
                        ).T
                        pixel_points_mask1 = pixel_points[:, 2]>0
                        # select points in front of the camera
                        pixel_points = pixel_points[pixel_points_mask1]
                        # normalize pixel points : (u,v,1)
                        image_points = pixel_points[:, :2] / pixel_points[:, 2:]
                        # filter out points outside the image
                        valid_mask = (
                            (image_points[:, 0] >= 0)
                            & (image_points[:, 0] < load_size[1])
                            & (image_points[:, 1] >= 0)
                            & (image_points[:, 1] < load_size[0])
                        )
                        pixel_points = pixel_points[valid_mask]     # pts_cam : (x,y,z)
                        image_points = image_points[valid_mask]     # pts_img : (u,v)
                        # compute depth map
                        depth_map = np.zeros(load_size)
                        depth_map[image_points[:, 1].astype(np.int32), image_points[:, 0].astype(np.int32)] = pixel_points[:, 2]
                        
                        # Visualize depth map
                        # depth_map_visual = (depth_map - np.min(depth_map)) / (np.max(depth_map) - np.min(depth_map)) * 255
                        # depth_map_visual = cv2.applyColorMap(cv2.convertScaleAbs(depth_map_visual, alpha=1.0), cv2.COLORMAP_JET)

                        # sampling points with smallest distance, since points are sparse, discard this
                        # depth_sort_idx = np.argsort(pixel_points[:,2])[::-1]
                        # image_points = image_points[depth_sort_idx]
                        # pixel_points = pixel_points[depth_sort_idx]
                        # depth_map[image_points[:, 1].astype(np.int32), image_points[:, 0].astype(np.int32)] = pixel_points[:, 2]
                        depth_maps.append(depth_map)
                        
                        pixel_points_mask1[pixel_points_mask1] = valid_mask

                        dynamic_point_mask[pixel_points_mask1] += \
                            dynamic_mask[image_points[:, 1].astype(np.int32), image_points[:, 0].astype(np.int32)]
                        
                        rgb_point[pixel_points_mask1, :] = image[image_points[:, 1].astype(np.int32), image_points[:, 0].astype(np.int32)]
                        vis_mask[pixel_points_mask1] = 1
                        thing_point_map[pixel_points_mask1] = thing_mask[image_points[:, 1].astype(np.int32), image_points[:, 0].astype(np.int32)]

                        
                        vehicle_moving_mask = np.zeros(len(pixel_points))
                        
                        if args.load_gt_bbox or args.load_castrack:
                            gt_bboxes_vis = []
                            for box in gt_bboxes:
                                box_center = box['translation']
                                camera_center = w2c[:3, :3] @ box_center + w2c[:3, 3:4].T
                                proj_center = intrinsics[int(len(camera_list))*t + idx] @ camera_center.T
                                proj_center = proj_center[:2] / proj_center[2]
                                proj_center = proj_center.squeeze()
                                valid = (
                                (proj_center[0] >= 0)
                                & (proj_center[0] < load_size[1])
                                & (proj_center[1] >= 0)
                                & (proj_center[1] < load_size[0])
                                )   
                                proj_center = proj_center.astype(np.int32)
                                if not valid:
                                    continue
                                gt_bboxes_vis.append(box)
                                if thing_mask[proj_center[1], proj_center[0]] == THING.VEHICLE:
                                    instance_id = instance_mask[proj_center[1], proj_center[0]]
                                    cid = semantic_mask[proj_center[1], proj_center[0]]
                                    box_mask = (instance_mask == instance_id) & (semantic_mask == cid)
                                    dynamic_mask[box_mask] = True
                                color = image[image_points[:, 1].astype(np.int32), image_points[:, 0].astype(np.int32)]
                                box_lidar_points = lidar_points[pixel_points_mask1]
                                canonical_point = box['rotation'].T @ (box_lidar_points.T - np.expand_dims(box['translation'], -1))
                                # box_point_mask = np.abs(canonical_point) < np.expand_dims(box['size'] / 2, -1) # TODO BOX SIZE / 2
                                # box_point_mask = box_point_mask.all(axis=0)
                                box_point_mask = np.linalg.norm(canonical_point, axis=0) < np.linalg.norm(box['size']) / 2
                                box_lidar_points = lidar_points[pixel_points_mask1][box_point_mask]
                                color_lidar_points = color[box_point_mask]

                                vehicle_moving_mask[box_point_mask] = 1
                                gid = box['gid']
                                if gid not in vehicle_points_dict.keys():
                                    vehicle_init_pose_dict[gid] = box
                                    vehicle_points_dict[gid] = box_lidar_points
                                    vehicle_colors_dict[gid] = color_lidar_points
                                else:
                                    init_box = vehicle_init_pose_dict[gid]
                                    canonicalized_lidar_points = box['rotation'].T @ (box_lidar_points.T - np.expand_dims(box['translation'], -1))
                                    init_lidar_points = init_box['rotation'] @ canonicalized_lidar_points + np.expand_dims(init_box['translation'], -1)
                                    vehicle_points_dict[gid] = np.concatenate([vehicle_points_dict[gid], init_lidar_points.T], axis=0)
                                    vehicle_colors_dict[gid] = np.concatenate([vehicle_colors_dict[gid], color_lidar_points], axis=0)
                                # visualize_point_clouds(vehicle_points_dict[gid], vehicle_colors_dict[gid])
                        else:
                            pixel_point_mask_t[cam_idx] = pixel_points_mask1
                            image_points_t[cam_idx] = image_points
                        gt_bboxes_list.append(gt_bboxes)
                        vis_mask[pixel_points_mask1] = (vis_mask[pixel_points_mask1] > 0) & (vehicle_moving_mask == 0)
                        vehicle_moving_mask_full[pixel_points_mask1] = vehicle_moving_mask
                        dynamic_mask_seman_list.append(dynamic_mask)
                    def draw_registration_result_original_color(source, target, transformation):
                        source_temp = copy.deepcopy(source)
                        source_temp.transform(transformation)
                        o3d.visualization.draw_geometries([source_temp, target],
                                                        zoom=0.5,
                                                        front=[-0.2458, -0.8088, 0.5342],
                                                        lookat=[1.7745, 2.2305, 0.9787],
                                                        up=[0.3109, -0.5878, -0.7468])
                    def icp_registration_colored(source, target, init_pose, max_correspondence_distance, source_color=None, target_color=None):
                        """Implementation notes."""
                        source_pcd = o3d.geometry.PointCloud()
                        source_pcd.points = o3d.utility.Vector3dVector(source)
                        source_pcd.colors = o3d.utility.Vector3dVector(source_color)
                        
                        target_pcd = o3d.geometry.PointCloud()
                        target_pcd.points = o3d.utility.Vector3dVector(target)
                        target_pcd.colors = o3d.utility.Vector3dVector(target_color)
                        
                        current_transformation = init_pose

                        radius = max_correspondence_distance
                        source = source_pcd
                        target = target_pcd
                        # source_down.estimate_normals(
                        #         o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))
                        # target_down.estimate_normals(
                        #         o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))

                        # # print("3-3. Applying colored point cloud registration")
                        # iteration = 50
                        try:
                            voxel_radius = [0.2, 0.1, 0.08]
                            max_iter = [50, 30, 14]
                            for scale in range(2):
                                iter = max_iter[scale]
                                radius = voxel_radius[scale]
                                # print([iter, radius, scale])

                                # print("3-1. Downsample with a voxel size %.2f" % radius)
                                if radius is not None:
                                    source_down = source.voxel_down_sample(radius)
                                    target_down = target.voxel_down_sample(radius)
                                else:
                                    source_down = source
                                    target_down = target
                                    radius = 0.1

                                # print("3-2. Estimate normal.")
                                source_down.estimate_normals(
                                    o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))
                                target_down.estimate_normals(
                                    o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))

                                # print("3-3. Applying colored point cloud registration")
                                result_icp = o3d.pipelines.registration.registration_colored_icp(
                                    source_down, target_down, radius, current_transformation,
                                    o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                                    o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-6,
                                                                                    relative_rmse=1e-6,
                                                                                    max_iteration=iter))
                                current_transformation = result_icp.transformation
                                # print(result_icp)
                            reg_p2p = result_icp
                        except Exception as e:
                            print(e)
                            reg_p2p = None
                            # reg_p2p = o3d.pipelines.registration.registration_icp(
                            #     source_pcd, target_pcd, max_correspondence_distance,
                            #     init=init_pose)

                        return reg_p2p
                    
                    def icp_registration(source, target, init_pose, max_correspondence_distance):
                        """Implementation notes."""
                        source_pcd = o3d.geometry.PointCloud()
                        source_pcd.points = o3d.utility.Vector3dVector(source)
                        
                        target_pcd = o3d.geometry.PointCloud()
                        target_pcd.points = o3d.utility.Vector3dVector(target)
                    
                        reg_p2p = o3d.pipelines.registration.registration_icp(
                                source_pcd, target_pcd, max_correspondence_distance,
                                init=init_pose)

                        return reg_p2p

                    def box_size_crop(pc, size, center=None):
                        center = np.median(pc, 0) if center is None else center
                        size = size / 2
                        distance = np.abs(pc - center)
                        out_mask = np.linalg.norm(distance, axis=-1) > np.linalg.norm(size)
                        in_mask = ~out_mask
                        return in_mask

                    # ASSOCIATE TRACKING RESULT IN 3 FRAMES & INIT VEHICLE POINT CLOUD 
                    vehicle_pcd_save_dir = os.path.join(data_root, scene_id, f'vehicle_pcd_{start_time}_{end_time}')
                    os.makedirs(vehicle_pcd_save_dir, exist_ok=True)
                    pred_boxes = {}
                    if (not args.load_gt_bbox) and (not args.load_castrack) and (not args.static_scene):
                        ground_plane, non_ground, plane_model = compute_ground_plane(lidar_points)

                        # Separate points above and below the plane
                        [a, b, c, d] = plane_model
                        distances = (a * lidar_points[:, 0] + b * lidar_points[:, 1] + c * lidar_points[:, 2] + d) / np.sqrt(a**2 + b**2 + c**2)
                        # above_plane = lidar_points[distances > 0.1]
                        tracking_t = {}
                        curr_vehicle_id_list = []
                        for cam_id in [2]:
                            curr_cam_dict = {}
                            image_points_i = image_points_t[cam_id]
                            pixel_point_mask_i = pixel_point_mask_t[cam_id]
                            for res in tracking_results[cam_id]:
                                if res['image_id'] == t + start_time:
                                    mask_res = np.array(mask_util.decode(res['mask'])).astype(float)
                                    kernel = np.ones((5, 5), np.uint8)
                                    mask_erode = cv2.erode(mask_res, kernel, iterations=1)
                                    res['mask'] = mask_res
                                    lidar_point_mask = pixel_point_mask_i.copy()
                                    lidar_point_mask[lidar_point_mask] = mask_erode[image_points_i[:, 1].astype(np.int32), image_points_i[:, 0].astype(np.int32)]
                                    on_ground_threshold = 0.1 if res['category_id'] == 'car' else 0.3
                                    lidar_point_mask = lidar_point_mask & (distances > on_ground_threshold)
                                    res['lidar_point_mask'] = lidar_point_mask
                                    res['has_enough_points'] = sum(lidar_point_mask) > args.vehicle_min_point_threshold 
                                        # if not ((res['category_id'] == 'truck' and res['image_id'] <= 79) or (res['track_id'] == 18 and res['image_id']<=100)) else None
                                    curr_cam_dict[res['track_id']] = res
                                    curr_vehicle_id_list.append((cam_id, res['track_id']))
                            tracking_t[cam_id] = curr_cam_dict

                        OVERLAP_POINT_THRESHOLD = args.overlap_point_threshold
                        for i_cam in [2]:
                            image_points_i = image_points_t[i_cam]
                            pixel_point_mask_i = pixel_point_mask_t[i_cam]
                            for obj1 in tracking_t[i_cam].values():
                                if not obj1['has_enough_points']:
                                    continue
                                obj1_lidar_point_mask = obj1['lidar_point_mask']
                                obj1_id = obj1['track_id']
                                obj1_mask = obj1['mask']
                                is_associate = False
                                # for j_cam in [3]:
                                #     for obj2 in tracking_t[j_cam].values():
                                #         if not obj2['has_enough_points']:
                                #             continue
                                #         obj2_lidar_point_mask = obj2['lidar_point_mask']
                                #         overlap_num = sum(obj1_lidar_point_mask & obj2_lidar_point_mask)
                                #         if overlap_num > OVERLAP_POINT_THRESHOLD:
                                #             is_associate = True
                                #             obj2_id = obj2['track_id']
                                #             obj2_mask = obj2['mask']
                                #             if (i_cam, obj1_id) in vehicle_id_transform_dict and (j_cam, obj2_id) in vehicle_id_transform_dict:
                                #                 common_id = vehicle_id_transform_dict[(i_cam, obj1_id)]
                                #                 change_id = vehicle_id_transform_dict[(j_cam, obj2_id)]
                                #                 if change_id != common_id:
                                #                     for k, v in vehicle_id_transform_dict.items():
                                #                         if v == change_id:
                                #                             vehicle_id_transform_dict[k] = common_id
                                #             elif (i_cam, obj1_id) in vehicle_id_transform_dict:
                                #                 vehicle_id_transform_dict[(j_cam, obj2_id)] = vehicle_id_transform_dict[(i_cam, obj1_id)]
                                #             elif (j_cam, obj2_id) in vehicle_id_transform_dict:
                                #                 vehicle_id_transform_dict[(i_cam, obj1_id)] = vehicle_id_transform_dict[(j_cam, obj2_id)]
                                #             else:
                                #                 vehicle_id_transform_dict[(i_cam, obj1_id)] = new_id
                                #                 vehicle_id_transform_dict[(j_cam, obj2_id)] = new_id
                                #                 new_id += 1
                                #             break
                                if (not is_associate) and ((i_cam, obj1_id) not in vehicle_id_transform_dict):
                                    vehicle_id_transform_dict[(i_cam, obj1_id)] = new_id
                                    new_id += 1


                        VEHICLE_SIZE = {'car': np.array([4, 2, 2]), 
                                        'bus': np.array([8, 3, 3]), 
                                        'truck': np.array([8, 3, 3])}
                        # INITIALIZE VEHICLE PC
                        # new_id is total id number
                        MIN_POINT_THRESHOLD = args.vehicle_min_point_threshold
                        for vehicle_id in range(new_id):
                            lidar_point_mask = np.zeros([len(lidar_points)]).astype(bool)
                            for k, v in vehicle_id_transform_dict.items():
                                if v == vehicle_id:
                                    if k not in curr_vehicle_id_list:
                                        continue
                                    cam_id, obj_id = k
                                    obj = tracking_t[cam_id][obj_id]
                                    lidar_point_mask = lidar_point_mask | obj['lidar_point_mask']
                            if (not lidar_point_mask.any()) or lidar_point_mask.sum() < MIN_POINT_THRESHOLD:
                                continue
                            curr_vehicle_points = lidar_points[lidar_point_mask]
                            curr_vehicle_colors = rgb_point[lidar_point_mask]

                            # Remove outliers using Open3D's statistical outlier removal
                            pcd = o3d.geometry.PointCloud()
                            pcd.points = o3d.utility.Vector3dVector(curr_vehicle_points)
                            pcd.colors = o3d.utility.Vector3dVector(curr_vehicle_colors)
                            
                            cl, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)
                            curr_vehicle_points = np.asarray(cl.points)
                            curr_vehicle_colors = np.asarray(cl.colors)
                            
                            size = VEHICLE_SIZE[obj['category_id']]
                            in_box_mask = box_size_crop(curr_vehicle_points, size)
                            # visualize_point_clouds(curr_vehicle_points, curr_vehicle_colors)
                            if in_box_mask.sum() < MIN_POINT_THRESHOLD:
                                continue
                            curr_vehicle_points = curr_vehicle_points[in_box_mask]
                            curr_vehicle_colors = curr_vehicle_colors[in_box_mask]

                            if vehicle_id not in vehicle_points_dict:
                                vehicle_points_dict[vehicle_id] = curr_vehicle_points - np.median(curr_vehicle_points, 0)
                                vehicle_colors_dict[vehicle_id] = curr_vehicle_colors
                                #  t = center, s = pre-defined
                                box = {'translation': np.median(curr_vehicle_points, 0),
                                    'rotation': np.eye(3),
                                    'size': VEHICLE_SIZE[obj['category_id']]}
                                rel_box = {'translation': np.array([0,0,0]),
                                            'rotation': np.eye(3),
                                            'size': VEHICLE_SIZE[obj['category_id']]}
                                pred_boxes[vehicle_id] = rel_box
                                vehicle_init_pose_dict[vehicle_id] = box
                                vehicle_previous_pose_dict[vehicle_id] = rel_box
                                # storePly(os.path.join(vehicle_pcd_save_dir, f'{vehicle_id}_{t}.ply'), vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id] * 255)

                            else:
                                 
                                canonical_model = vehicle_points_dict[vehicle_id]
                                prev_rot = vehicle_previous_pose_dict[vehicle_id]['rotation']
                                curr_vehicle_points = curr_vehicle_points - vehicle_init_pose_dict[vehicle_id]['translation']
                                init_pose = np.eye(4)
                                init_pose[:3,:3] = prev_rot
                                init_pose[:3, 3] = (np.median(curr_vehicle_points, 0)).T
                                # visualize_point_clouds(curr_vehicle_points, curr_vehicle_colors)
                                # visualize_point_clouds(vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id])
                                reg_p2p = icp_registration_colored(canonical_model, curr_vehicle_points, 
                                                           init_pose, max_correspondence_distance=args.icp_corr_dist,
                                                           source_color=vehicle_colors_dict[vehicle_id], target_color=curr_vehicle_colors)
                                icp_color_success = True
                                if reg_p2p is None:
                                    reg_p2p = icp_registration(canonical_model, curr_vehicle_points, 
                                                           init_pose, max_correspondence_distance=args.icp_corr_dist)
                                    icp_color_success = False
                                    
                                if reg_p2p.fitness < 0.1:
                                    # FITNESS TOO LOW, SKIP THE POSE UPDATE
                                    print(t, vehicle_id, 'fitness too low, discard')
                                    continue
                                pose_t = reg_p2p.transformation
                                if np.isnan(pose_t).any():
                                    pose_t = init_pose
                                rel_box = \
                                    {'rotation': pose_t[:3, :3],
                                    'translation': pose_t[:3, 3],
                                    'size': vehicle_previous_pose_dict[vehicle_id]['size']}
                                vehicle_previous_pose_dict[vehicle_id] = rel_box
                                pred_boxes[vehicle_id] = rel_box
                                canonical_curr_points = np.dot(pose_t[:3, :3].T, (curr_vehicle_points - pose_t[:3, 3]).T).T
                                # if ((obj['category_id'] == 'truck' and t == 15) or (vehicle_id == 6 and t == 36)):
                                #     # RECENTER
                                #     center = np.median(canonical_curr_points, 0)
                                #     canonical_curr_points = canonical_curr_points - center
                                #     vehicle_init_pose_dict[vehicle_id]['translation'] += center
                                #     vehicle_points_dict[vehicle_id] = canonical_curr_points
                                #     vehicle_colors_dict[vehicle_id] = curr_vehicle_colors
                                #     continue
                                # canonical_curr_points = np.dot(pose_t[:3, :3], curr_vehicle_points.T).T + pose_t[:3, 3]
                                canonical_model_update = np.concatenate([canonical_model, canonical_curr_points])
                                init_pose_reverse = np.eye(4)
                                init_pose_reverse[:3,:3] = prev_rot.T
                                reverse_fitness = len(np.unique(np.array(reg_p2p.correspondence_set)[:,1])) / len(curr_vehicle_points)
                                # print(t, vehicle_id, reg_p2p.fitness, reverse_fitness)
                                # if vehicle_id == 4:
                                #     visualize_point_clouds(canonical_model_update, np.concatenate([vehicle_colors_dict[vehicle_id], curr_vehicle_colors]))
                                if (reverse_fitness < args.icp_fitness and reg_p2p.fitness < args.icp_fitness) or not icp_color_success:
                                    # FITNESS LOW, SKIP THE RECON
                                    print(t, vehicle_id, reg_p2p.fitness, 'skip the recon')
                                    # storePly(os.path.join(vehicle_pcd_save_dir, f'{vehicle_id}_canonical_{t}.ply'), canonical_model, vehicle_colors_dict[vehicle_id] * 255)
                                    # storePly(os.path.join(vehicle_pcd_save_dir, f'{vehicle_id}_current_{t}.ply'), curr_vehicle_points, curr_vehicle_colors * 255)
                                    # storePly(os.path.join(vehicle_pcd_save_dir, f'{vehicle_id}_combine_{t}.ply'), canonical_model_update, np.concatenate([vehicle_colors_dict[vehicle_id], curr_vehicle_colors]) * 255)
                                    continue
                                in_box_mask = box_size_crop(canonical_model_update, vehicle_previous_pose_dict[vehicle_id]['size'])
                                # visualize_point_clouds(canonical_model_update, np.concatenate([vehicle_colors_dict[vehicle_id], curr_vehicle_colors]))
                                # if vehicle_id == 0:
                                #     visualize_point_clouds(curr_vehicle_points, curr_vehicle_colors)
                                #     visualize_point_clouds(vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id])
                                #     visualize_point_clouds(canonical_model_update, np.concatenate([vehicle_colors_dict[vehicle_id], curr_vehicle_colors]))
                                # RECENTER
                                center = np.median(canonical_model_update[in_box_mask], 0)
                                if np.linalg.norm(center) > 0.2:
                                    print('recenter:', vehicle_id)
                                    canonical_model_update = canonical_model_update - center
                                    vehicle_init_pose_dict[vehicle_id]['translation'] += center
                                    # rel_box['translation'] = rel_box['translation'] + center
                                    # vehicle_previous_pose_dict[vehicle_id] = rel_box
                                    # pred_boxes[vehicle_id] = rel_box
                                    # pred_boxes_list_new = []
                                    # for idx, box_dict in enumerate(pred_boxes_list):
                                    #     if vehicle_id in box_dict:
                                    #         box_dict[vehicle_id]['translation'] = box_dict[vehicle_id]['translation'] - center
                                    #     pred_boxes_list_new.append(box_dict)
                                    # pred_boxes_list = pred_boxes_list_new
                                if in_box_mask.sum() < MIN_POINT_THRESHOLD:
                                    vehicle_points_dict.pop(vehicle_id)
                                    vehicle_colors_dict.pop(vehicle_id)
                                    vehicle_previous_pose_dict.pop(vehicle_id)
                                    vehicle_init_pose_dict.pop(vehicle_id)
                                else:
                                    vehicle_points_dict[vehicle_id] = canonical_model_update[in_box_mask]
                                    vehicle_colors_dict[vehicle_id] = np.concatenate([vehicle_colors_dict[vehicle_id], curr_vehicle_colors])[in_box_mask]
                                    # storePly(os.path.join(vehicle_pcd_save_dir, f'{vehicle_id}_{t}.ply'), vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id] * 255)
                                    # visualize_point_clouds(vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id])
                    pred_boxes_list.append(pred_boxes)

                # # compute lidar directions
                # lidar_directions = lidar_points - lidar_origins
                # lidar_ranges = np.linalg.norm(lidar_directions, axis=-1, keepdims=True)
                # lidar_directions = lidar_directions / lidar_ranges
                # # time indices as timestamp
                # #lidar_timestamps = np.ones_like(lidar_ranges).squeeze(-1) * t
                # accumulated_num_rays += len(lidar_ranges)

                # origins.append(lidar_origins)
                # directions.append(lidar_directions)
                # ranges.append(lidar_ranges)
                # laser_ids.append(lidar_ids)
                
                # points.append(lidar_points)
                sh = RGB2SH(rgb_point)
                if args.filter_vis_point:
                    points.append(lidar_points[(vis_mask > 0)])
                    shs.append(sh[(vis_mask > 0)])
                    thing_point_maps.append(thing_point_map[(vis_mask > 0)])
                else:
                    if args.load_gt_bbox or args.load_castrack:
                        reserve_mask = vehicle_moving_mask_full == 0
                        points.append(lidar_points[reserve_mask])
                        shs.append(sh[reserve_mask])
                        thing_point_maps.append(thing_point_map[reserve_mask])
                    else:
                        points.append(lidar_points)
                        shs.append(sh)
                        thing_point_maps.append(thing_point_map)
                    


            #origins = np.concatenate(origins, axis=0)
            #directions = np.concatenate(directions, axis=0)
            #ranges = np.concatenate(ranges, axis=0)
            #laser_ids = np.concatenate(laser_ids, axis=0)
            points = np.concatenate(points, axis=0)
            shs = np.concatenate(shs, axis=0)
            thing_point_maps = np.concatenate(thing_point_maps, axis=0)
            # filter points by cam_aabb 
            cam_aabb_mask = np.all((points >= aabb[0]) & (points <= aabb[1]), axis=-1)
            points = points[cam_aabb_mask]
            shs = shs[cam_aabb_mask]
            thing_point_maps = thing_point_maps[cam_aabb_mask]
            points_all = points.copy()
            shs_all = shs.copy()
            # static point
            static_point_maps = (thing_point_maps == THING.STATIC_OBJECT) | (thing_point_maps == THING.ROAD) | (thing_point_maps == THING.VEHICLE)
            points = points_all[static_point_maps]
            shs = shs_all[static_point_maps]
            static_thing_maps = thing_point_maps[static_point_maps]
            # dynamic point
            dynamic_point_maps = (thing_point_maps == THING.DYNAMIC_OBJECT) 
            dynamic_points = points_all[dynamic_point_maps]
            dynamic_shs = shs_all[dynamic_point_maps]
            dynamic_thing_maps = thing_point_maps[dynamic_point_maps]

            # construct occupancy grid to aid densification
            if save_occ_grid:
                #occ_grid_shape = (int(np.ceil((aabb[1, 0] - aabb[0, 0]) / occ_voxel_size)),
                #                    int(np.ceil((aabb[1, 1] - aabb[0, 1]) / occ_voxel_size)),
                #                    int(np.ceil((aabb[1, 2] - aabb[0, 2]) / occ_voxel_size)))
                if not os.path.exists(os.path.join(data_root, "occ_grid.npy")) or recompute_occ_grid:
                    occ_grid = get_OccGrid(points, aabb, occ_voxel_size)
                    np.save(os.path.join(data_root, "occ_grid.npy"), occ_grid)
                else:
                    occ_grid = np.load(os.path.join(data_root, "occ_grid.npy"))
                print(f'Lidar points num : {len(points)}')
                print("occ_grid shape : ", occ_grid.shape)
                print(f'occ voxel num :{occ_grid.sum()} from {occ_grid.size} of ratio {occ_grid.sum()/occ_grid.size}')
            
            # downsample points
            # points,shs = GridSample3D(points, shs)
            # print("grid sampled points: ", points.shape)

            print(f'original downsampled point {len(points)}')
            if len(points)>num_pts:
                downsampled_indices = np.random.choice(
                    len(points), num_pts, replace=False
                )
                points = points[downsampled_indices]
                shs = shs[downsampled_indices]
                static_thing_maps = static_thing_maps[downsampled_indices]
                
            # check
            #voxel_coords = np.floor((points - aabb[0]) / occ_voxel_size).astype(int)
            #occ = occ_grid[voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]]
            #origins = origins[downsampled_indices] 
            
            xyz_min = np.min(points,axis=0)
            xyz_max = np.max(points,axis=0)
            print("init lidar xyz min:",xyz_min)
            print("init lidar xyz max:",xyz_max)        # lidar-points aabb (range)
            if use_bg_gs:
                fg_aabb_center, fg_aabb_size = (aabb[0] + aabb[1]) / 2, aabb[1] - aabb[0] # cam-frustum aabb
                # use bg_scale to scale the aabb
                bg_gs_aabb = np.stack([fg_aabb_center - fg_aabb_size * bg_scale / 2, 
                            fg_aabb_center + fg_aabb_size * bg_scale / 2], axis=0)
                bg_aabb_center, bg_aabb_size = (bg_gs_aabb[0] + bg_gs_aabb[1]) / 2, bg_gs_aabb[1] - bg_gs_aabb[0]
                # add bg_gs_aabb SURFACE points
                bg_points = sample_on_aabb_surface(bg_aabb_center, bg_aabb_size, 1000)
                print("bg_gs_points min:",np.min(bg_points,axis=0))
                print("bg_gs_points max:",np.max(bg_points,axis=0))
                # DO NOT add bg_gs_points to points
                #points = np.concatenate([points, bg_points], axis=0)
                #shs = np.concatenate([shs, np.random.random((len(bg_points), 3)) / 255.0], axis=0)
                bg_shs = np.random.random((len(bg_points), 3)) / 255.0
                # visualize
                #from utils.general_utils import visualize_points
                #visualize_points(points, fg_aabb_center, fg_aabb_size)
                
            if split_dynamic:
                road_pcd = BasicPointCloud(points=points[static_thing_maps==THING.ROAD], colors=SH2RGB(shs[static_thing_maps==THING.ROAD]), 
                                        normals=np.zeros((len(points[static_thing_maps==THING.ROAD]), 3)))
                z_max = xyz_max[2]
                sky_pts_x_num = int(np.sqrt(args.sky_pt_num))
                sky_pts_num = sky_pts_x_num ** 2
                sky_points = np.zeros([sky_pts_num, 3])
                sky_colors = np.ones([sky_pts_num, 3])
                x_sky = np.linspace(aabb[0,0], aabb[1,0], sky_pts_x_num)
                y_sky = np.linspace(aabb[0,1], aabb[1,1], sky_pts_x_num)
                xv, yv = np.meshgrid(x_sky, y_sky)
                sky_points[:, 0] = xv.flatten()
                sky_points[:, 1] = yv.flatten()
                sky_points[:, 2] = args.sky_height
                sky_pcd = BasicPointCloud(points=sky_points, colors=sky_colors, 
                                        normals=np.zeros((sky_pts_num, 3)))
                dynamic_pcd = BasicPointCloud(points=dynamic_points, colors=SH2RGB(dynamic_shs), normals=np.zeros((len(dynamic_points), 3))) 

                if args.load_gt_bbox or args.load_castrack:
                    static_vehicle_points = points[static_thing_maps==THING.VEHICLE]
                    static_vehicle_shs = shs[static_thing_maps==THING.VEHICLE]
                    static_vehicle_pcd = BasicPointCloud(points=static_vehicle_points, colors=SH2RGB(static_vehicle_shs), 
                                            normals=np.zeros_like(static_vehicle_points))
                    vehicle_pcd = None
                    vehicle_pcd_dict = {}
                    for key in vehicle_points_dict.keys():
                        vehicle_pcd_dict[key] = BasicPointCloud(points=vehicle_points_dict[key], colors=vehicle_colors_dict[key], 
                                            normals=np.zeros_like(vehicle_points_dict[key]))
                        vehicle_id = key
                        storePly(os.path.join(vehicle_pcd_save_dir, f'gt_{vehicle_id}.ply'), vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id] * 255)
                        # visualize_point_clouds(vehicle_points_dict[key], vehicle_colors_dict[key])
                    points = points[static_thing_maps==THING.STATIC_OBJECT]
                    shs = shs[static_thing_maps==THING.STATIC_OBJECT]
                elif args.static_scene:
                    static_vehicle_points = points[static_thing_maps==THING.VEHICLE]
                    static_vehicle_shs = shs[static_thing_maps==THING.VEHICLE]
                    static_vehicle_pcd = BasicPointCloud(points=static_vehicle_points, colors=SH2RGB(static_vehicle_shs), 
                                            normals=np.zeros_like(static_vehicle_points))
                    vehicle_pcd = None
                    vehicle_pcd_dict = {}
                    points = points[static_thing_maps==THING.STATIC_OBJECT]
                    shs = shs[static_thing_maps==THING.STATIC_OBJECT]
                else:
                    points = points[static_thing_maps==THING.STATIC_OBJECT]
                    shs = shs[static_thing_maps==THING.STATIC_OBJECT]
                    # try to know which vehicle is moving
                    MOVING_THRESHOLD = args.vehicle_moving_threshold
                    vehicle_pcd_dict = {}
                    static_vehicle_points = []
                    static_vehicle_colors = []
                    static_ids = []
                    dynamic_ids = []
                    
                    for vehicle_id in range(new_id):
                        if vehicle_id not in vehicle_points_dict:
                            continue
                        if np.linalg.norm(vehicle_previous_pose_dict[vehicle_id]['translation']) < MOVING_THRESHOLD:
                            # static
                            static_vehicle_points.append(vehicle_points_dict[vehicle_id])
                            static_vehicle_colors.append(vehicle_colors_dict[vehicle_id])
                            vehicle_init_pose_dict.pop(vehicle_id)
                            static_ids.append(vehicle_id)
                        else:
                            # dynamic
                            vehicle_pcd_dict[vehicle_id] = BasicPointCloud(points=vehicle_points_dict[vehicle_id] + vehicle_init_pose_dict[vehicle_id]['translation'], colors=vehicle_colors_dict[vehicle_id], 
                                normals=np.zeros_like(vehicle_points_dict[vehicle_id]))
                            storePly(os.path.join(vehicle_pcd_save_dir, f'{vehicle_id}.ply'), vehicle_points_dict[vehicle_id], vehicle_colors_dict[vehicle_id] * 255)
                            dynamic_ids.append(vehicle_id)
                    # modify dynamic mask by setting all static vehicle points to 0
                    dynamic_track_obj_ids = {k:[] for k in camera_list}
                    for vehicle_id in dynamic_ids:
                        for k, v in vehicle_id_transform_dict.items():
                            if v == vehicle_id:
                                cam_idx, obj_id = k
                                dynamic_track_obj_ids[cam_idx].append(obj_id)
                    for t in range(end_time-start_time):
                        for idx, cam_idx in enumerate(camera_list):
                            img_idx = int(len(camera_list))*t + idx
                            dynamic_mask = dynamic_mask_seman_list[img_idx]
                            for obj_id in dynamic_track_obj_ids[cam_idx]:
                                for res in tracking_results[cam_idx]:
                                    if res['track_id'] == obj_id and res['image_id'] == t + start_time:
                                        mask = res['mask']
                                        dynamic_mask[mask.astype(bool)] = 1
                            dynamic_mask_seman_list[img_idx] = dynamic_mask

                    if len(static_vehicle_points) > 0:
                        static_vehicle_points = np.concatenate(static_vehicle_points)
                        static_vehicle_colors = np.concatenate(static_vehicle_colors)
                        static_vehicle_pcd = BasicPointCloud(points=static_vehicle_points, colors=static_vehicle_colors, 
                                                normals=np.zeros_like(static_vehicle_points))
                        storePly(os.path.join(vehicle_pcd_save_dir, f'static.ply'), static_vehicle_points, static_vehicle_colors * 255)
                    else:
                        static_vehicle_pcd = BasicPointCloud(points=np.zeros([0,3]), colors=np.zeros([0,3]), 
                                                normals=np.zeros([0,3]))
                    vehicle_pcd = None
                    gt_bboxes_list = []
                    for boxes in pred_boxes_list:
                        gt_bboxes = []
                        for k, v in boxes.items():
                            v['gid'] = k
                            gt_bboxes.append(v)
                        for _ in range(len(camera_list)):
                            gt_bboxes_list.append(gt_bboxes)
                    
            else:
                dynamic_pcd = None
                road_pcd = None
                sky_pcd = None
                vehicle_pcd_dict = None
                
            # save ply
            ply_path = os.path.join(data_root, "ds-points3d.ply")
            storePly(ply_path, points, SH2RGB(shs) * 255)
            pcd = BasicPointCloud(points=points, colors=SH2RGB(shs), normals=np.zeros((len(points), 3)))  
            if use_bg_gs:
                bg_ply_path = os.path.join(data_root, "ds-bg-points3d.ply")
                storePly(bg_ply_path, bg_points, SH2RGB(bg_shs) * 255)
                bg_pcd = BasicPointCloud(points=bg_points, colors=SH2RGB(bg_shs), normals=np.zeros((len(bg_points), 3)))
            else:
                bg_pcd, bg_ply_path = None, None
            # load depth maps
            if load_depthmap:
                assert depth_maps is not None, "should not use random-init-gs, ans set load_depthmap=True"
                depth_maps = np.stack(depth_maps, axis=0)
            

    # ------------------
    # prepare cam-pose dict
    # ------------------
    train_frames_list = [] # time, transform_matrix(c2w), img_path
    test_frames_list = []
    full_frames_list = []
    for idx, t in enumerate(train_timestamps):
        frame_dict = dict(  time = time_line[t+start_time-original_start_time],
                            transform_matrix = cam_to_worlds[train_idx[idx]],
                            file_path = img_filepaths[train_idx[idx]],
                            intrinsic = intrinsics[train_idx[idx]],
                            load_size = [load_size[1], load_size[0]],   # [w, h] for PIL.resize
                            sky_mask_path = sky_mask_filepaths[train_idx[idx]] if load_sky_mask else None,
                            depth_map = depth_maps[train_idx[idx]] if load_depthmap else None,
                            semantic_mask = thing_masks[train_idx[idx]] if load_panoptic_mask else None,
                            instance_mask = instance_masks[train_idx[idx]] if load_panoptic_mask else None,
                            sam_mask_path = sam_mask_filepaths[train_idx[idx]] if load_sam_mask else None,
                            feat_map_path = feat_map_filepaths[train_idx[idx]] if load_feat_map else None,
                            dynamic_mask_path = dynamic_mask_filepaths[train_idx[idx]] if load_dynamic_mask else None,
                            gt_bboxes = gt_bboxes_list[train_idx[idx]] if len(gt_bboxes_list)>0 else None,
                            dynamic_mask = dynamic_mask_seman_list[train_idx[idx]] if len(dynamic_mask_seman_list)>0 else None,
                            vehicle_points = vehicle_points_list[train_idx[idx]] if len(vehicle_points_list)>0 else None,
                            vehicle_colors=vehicle_colors_list[train_idx[idx]] if len(vehicle_colors_list)>0 else None,
                            clip_id = (t+start_time-original_start_time) // args.clip_length if load_clip else 0,
        )
        train_frames_list.append(frame_dict)
    for idx, t in enumerate(test_timestamps):
        frame_dict = dict(  time = time_line[t+start_time-original_start_time],
                            transform_matrix = cam_to_worlds[test_idx[idx]],
                            file_path = img_filepaths[test_idx[idx]],
                            intrinsic = intrinsics[test_idx[idx]],
                            load_size = [load_size[1], load_size[0]],   # [w, h] for PIL.resize
                            sky_mask_path = sky_mask_filepaths[test_idx[idx]] if load_sky_mask else None,
                            depth_map = depth_maps[test_idx[idx]] if load_depthmap else None,
                            semantic_mask = thing_masks[test_idx[idx]] if load_panoptic_mask else None,
                            instance_mask = instance_masks[test_idx[idx]] if load_panoptic_mask else None,
                            sam_mask_path = sam_mask_filepaths[test_idx[idx]] if load_sam_mask else None,
                            feat_map_path = feat_map_filepaths[test_idx[idx]] if load_feat_map else None,
                            dynamic_mask_path = dynamic_mask_filepaths[test_idx[idx]] if load_dynamic_mask else None,
                            gt_bboxes = gt_bboxes_list[test_idx[idx]] if len(gt_bboxes_list)>0 else None,
                            dynamic_mask = dynamic_mask_seman_list[test_idx[idx]] if len(dynamic_mask_seman_list)>0 else None,
                            vehicle_points = vehicle_points_list[test_idx[idx]] if len(vehicle_points_list)>0 else None,
                            vehicle_colors=vehicle_colors_list[test_idx[idx]] if len(vehicle_colors_list)>0 else None,
                            clip_id = (t+start_time-original_start_time) // args.clip_length if load_clip else 0,
        )
        test_frames_list.append(frame_dict)
    if len(test_timestamps)==0:
        full_frames_list = train_frames_list
    else:
        for idx, t in enumerate(timestamps):
            frame_dict = dict(  time = time_line[t+start_time-original_start_time],
                                transform_matrix = cam_to_worlds[full_idx[idx]],
                                file_path = img_filepaths[full_idx[idx]],
                                intrinsic = intrinsics[full_idx[idx]],
                                load_size = [load_size[1], load_size[0]],   # [w, h] for PIL.resize
                                sky_mask_path = sky_mask_filepaths[full_idx[idx]] if load_sky_mask else None,
                                depth_map = depth_maps[full_idx[idx]] if load_depthmap else None,
                                semantic_mask = thing_masks[full_idx[idx]] if load_panoptic_mask else None,
                                instance_mask = instance_masks[full_idx[idx]] if load_panoptic_mask else None,
                                sam_mask_path = sam_mask_filepaths[full_idx[idx]] if load_sam_mask else None,
                                feat_map_path = feat_map_filepaths[full_idx[idx]] if load_feat_map else None,
                                dynamic_mask_path = dynamic_mask_filepaths[full_idx[idx]] if load_dynamic_mask else None,
                                gt_bboxes = gt_bboxes_list[full_idx[idx]] if len(gt_bboxes_list)>0 else None,
                                dynamic_mask = dynamic_mask_seman_list[full_idx[idx]] if len(dynamic_mask_seman_list)>0 else None,
                                vehicle_points = vehicle_points_list[full_idx[idx]] if len(vehicle_points_list)>0 else None,
                                vehicle_colors=vehicle_colors_list[full_idx[idx]] if len(vehicle_colors_list)>0 else None,
                                clip_id = (t+start_time-original_start_time) // args.clip_length if load_clip else 0,
            )
            full_frames_list.append(frame_dict)
    
    # ------------------
    # load cam infos: image, c2w, intrinsic, load_size
    # ------------------
    print("Reading Training Transforms")
    train_cam_infos = constructCameras_kitti(train_frames_list, white_background, timestamp_mapper, 
                                             load_intrinsic=load_intrinsic, load_c2w=load_c2w,start_time=start_time,
                                             original_start_time=original_start_time)
    print("Reading Test Transforms")
    test_cam_infos = constructCameras_kitti(test_frames_list, white_background, timestamp_mapper,
                                            load_intrinsic=load_intrinsic, load_c2w=load_c2w,start_time=start_time,
                                            original_start_time=original_start_time)
    print("Reading Full Transforms")
    # full_cam_infos = constructCameras_waymo(full_frames_list, white_background, timestamp_mapper,
    #                                         load_intrinsic=load_intrinsic, load_c2w=load_c2w,start_time=start_time,original_start_time=original_start_time)
    full_cam_infos = copy.copy(train_cam_infos)
    full_cam_infos.extend(test_cam_infos)
    
    #print("Generating Video Transforms")
    #video_cam_infos = generateCamerasFromTransforms_waymo(test_frames_list, max_time)
    # if not eval:
    #     train_cam_infos.extend(test_cam_infos)
    #     test_cam_infos = []
    nerf_normalization = getNerfppNorm(train_cam_infos)


    #     for cam in train_cam_infos+test_cam_infos:
    #         if cam.semantic_mask is not None and cam.instance_mask is not None:
    #             panoptic_object_ids = get_panoptic_id(cam.semantic_mask, cam.instance_mask).unique()
    #             panoptic_object_ids_list.append(panoptic_object_ids)
    #     # get unique panoptic_objects_ids
    #     panoptic_object_ids = torch.cat(panoptic_object_ids_list).unique().sort()[0].tolist()
    #     num_panoptic_objects = len(panoptic_object_ids)
    #     # map panoptic_id to idx
    #     for idx, panoptic_id in enumerate(panoptic_object_ids):
    #         panoptic_id_to_idx[panoptic_id] = idx

    
    scene_info = SceneInfo(point_cloud=pcd,
                           bg_point_cloud=bg_pcd,
                           dynamic_point_cloud=dynamic_pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           full_cameras=full_cam_infos,
                           #video_cameras=video_cam_infos,
                           nerf_normalization=nerf_normalization,
                           # background settings
                        #    ply_path=pts_path,
                        #    bg_ply_path=bg_ply_path,
                           cam_frustum_aabb=aabb,
                           # panoptic segs
                        #    num_panoptic_objects=num_panoptic_objects,
                        #    panoptic_object_ids=panoptic_object_ids,
                        #    panoptic_id_to_idx=panoptic_id_to_idx,
                           # occ grid
                           occ_grid=occ_grid if save_occ_grid else None,
                           road_pcd = road_pcd,
                           sky_pcd = sky_pcd,
                           static_vehicle_pcd=static_vehicle_pcd,
                           vehicle_pcd_dict=vehicle_pcd_dict,
                           vehicle_init_pose_dict=vehicle_init_pose_dict,
                           vehicle_pcd=vehicle_pcd
                           )

    return scene_info


def GridSample3D(in_pc,in_shs, voxel_size=0.013):
    in_pc_ = in_pc[:,:3].copy()
    quantized_pc = np.around(in_pc_ / voxel_size)
    quantized_pc -= np.min(quantized_pc, axis=0)
    pc_boundary = np.max(quantized_pc, axis=0) - np.min(quantized_pc, axis=0)
    
    voxel_index = quantized_pc[:,0] * pc_boundary[1] * pc_boundary[2] + quantized_pc[:,1] * pc_boundary[2] + quantized_pc[:,2]
    
    split_point, index = get_split_point(voxel_index)
    
    in_points = in_pc[index,:]
    out_points = in_points[split_point[:-1],:]
    
    in_colors = in_shs[index]
    out_colors = in_colors[split_point[:-1]]
    
    # out_pc =out_points
    # #remap index in_pc to out_pc
    # remap = np.zeros(in_pc.points.shape[0])
        
    # for ind in range(len(split_point)-1):
    #     cur_start = split_point[ind]
    #     cur_end = split_point[ind+1]
    #     remap[cur_start:cur_end] = ind
    
    # remap_back = remap.copy()
    # remap_back[index] = remap
    
    # remap_back = remap_back.astype(np.int64)
    return out_points,out_colors

def get_split_point(labels):
    index = np.argsort(labels)
    label = labels[index]
    label_shift = label.copy()
    
    label_shift[1:] = label[:-1]
    remain = label - label_shift
    step_index = np.where(remain > 0)[0].tolist()
    step_index.insert(0,0)
    step_index.append(labels.shape[0])
    return step_index,index
