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

import torch
import math
import numpy as np
# import sys
# print('sys.path = ', sys.path)
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from time import time as get_time
from utils.refs import THING

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, 
           stage="fine",return_decomposition=False,return_dx=False,render_feat=False,render_dyn_acc=False, return_road_sky=False,
           return_semantic_decomposition=False, return_dynamic_init=False, use_gt_pose_inference=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    
    means3D = pc.get_xyz

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=pipe.debug
    )
    time = torch.tensor(viewpoint_camera.time).to(means3D.device).repeat(means3D.shape[0],1)        

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # means3D = pc.get_xyz
    # add deformation to each points
    # deformation = pc.get_deformation

    
    means2D = screenspace_points
    opacity = pc._opacity
    shs = pc.get_features

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc._scaling
        rotations = pc._rotation
    deformation_point = pc._deformation_table
    if "coarse" in stage:
        means3D_final, scales_final, rotations_final, opacity_final, shs_final = means3D, scales, rotations, opacity, shs
       
    elif "fine" in stage:
        # time0 = get_time()
        # means3D_deform, scales_deform, rotations_deform, opacity_deform = pc._deformation(means3D[deformation_point], scales[deformation_point], 
        #                                                                  rotations[deformation_point], opacity[deformation_point],
        #                                                                  time[deformation_point])
        
        means3D_final, scales_final, rotations_final, opacity_final, shs_final = means3D.clone(), scales.clone(), rotations.clone(), opacity.clone(), shs.clone()
        # dx = pc._deformation.forward_motion(means3D[deformation_point], time[deformation_point])
        if deformation_point.sum().item() > 0:
            if pc.norm_dynamic_scale:
                scales_deform = scales[deformation_point, 0]
                scales_deform = scales_deform.unsqueeze(1).repeat(1,3)
            else:
                scales_deform = scales[deformation_point]
            means3D_deform, scales_deform, rotations_deform, opacity_deform, shs_deform, dx, feat, dshs, ds, dr, do = \
                pc._deformation(means3D[deformation_point], scales_deform, 
                                rotations[deformation_point], opacity[deformation_point], shs[deformation_point],
                                time[deformation_point])
           
            if use_gt_pose_inference:  
                gt_bboxes = viewpoint_camera.gt_bboxes
                for box in gt_bboxes:
                    if box['gid'] in pc.vehicle_init_pose_dict:
                        init_pose = pc.vehicle_init_pose_dict[box['gid']]
                        vehicle_idx = pc.vehicle_gid2idx[box['gid']]
                        point_mask = pc._vehicle_idx_table[pc._deformation_table] == vehicle_idx
                        if point_mask.sum() > 0:
                            means3D_deform[point_mask] = box['translation'].cuda() + (box['rotation'].cuda() @ init_pose['rotation'].cuda().T @ (means3D[deformation_point][point_mask] - init_pose['translation'].cuda()).T).T
            means3D_final[deformation_point] = means3D_deform
            scales_final[deformation_point] = scales_deform
            rotations_final[deformation_point] = rotations_deform
            opacity_final[deformation_point] = opacity_deform
            shs_final[deformation_point] = shs_deform

        # means3D_final, scales_final, rotations_final, opacity_final, shs_final, dx, feat, dshs = pc._deformation(means3D, scales, 
        #                                                          rotations, opacity, shs,
        #                                                          time)
    else:
        raise NotImplementedError



    # time2 = get_time()
    # print("asset value:",time2-time1)
    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)
    opacity = pc.opacity_activation(opacity_final)
    # print(opacity.max())
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    # shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = shs_final.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            # print(sh2rgb.max())
            # print(sh2rgb.min())
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
            # print(colors_precomp.max())
            # print(colors_precomp.min())
        else:
            pass
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # time3 = get_time()
    if colors_precomp is not None:
        shs_final = None
        if colors_precomp.shape[0] == deformation_point.sum().item():
            means3D_final = means3D_final[deformation_point]
            means2D = means2D[deformation_point]
            opacity = opacity[deformation_point]
            scales_final = scales_final[deformation_point]
            rotations_final = rotations_final[deformation_point]
            cov3D_precomp = cov3D_precomp[deformation_point] if cov3D_precomp is not None else None
        
    rendered_image, radii, depth = rasterizer(
        means3D = means3D_final,
        means2D = means2D,
        shs = shs_final,
        colors_precomp = colors_precomp, # [N,3]
        opacities = opacity,
        scales = scales_final,
        rotations = rotations_final,
        cov3D_precomp = cov3D_precomp)
    # time4 = get_time()
    # print("rasterization:",time4-time3)
    # breakpoint()
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    result_dict = {}
    
    result_dict.update({
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter" : radii > 0,
        "radii": radii,
        "depth":depth})


    if return_decomposition:
        # dx_abs = torch.abs(dx) # [N,3]
        # max_values = torch.max(dx_abs, dim=1)[0] # [N]
        # thre = torch.mean(max_values)
        
        dynamic_mask = deformation_point
        # dynamic_points = np.sum(dynamic_mask).item()
        if dynamic_mask.sum().item() > 0:
            rendered_image_d, radii_d, depth_d = rasterizer(
                means3D = means3D_final[dynamic_mask],
                means2D = means2D[dynamic_mask],
                shs = shs_final[dynamic_mask] if shs_final is not None else None,
                colors_precomp = colors_precomp[dynamic_mask] if colors_precomp is not None else None, # [N,3]
                opacities = opacity[dynamic_mask],
                scales = scales_final[dynamic_mask],
                rotations = rotations_final[dynamic_mask],
                cov3D_precomp = cov3D_precomp[dynamic_mask] if cov3D_precomp is not None else None)
        else:
            rendered_image_d, radii_d, depth_d = None, None, None
        
        rendered_image_s, radii_s, depth_s = rasterizer(
            means3D = means3D_final[~dynamic_mask],
            means2D = means2D[~dynamic_mask],
            shs = shs_final[~dynamic_mask] if shs_final is not None else None,
            colors_precomp = colors_precomp[~dynamic_mask] if colors_precomp is not None else None, # [N,3]
            opacities = opacity[~dynamic_mask],
            scales = scales_final[~dynamic_mask],
            rotations = rotations_final[~dynamic_mask],
            cov3D_precomp = cov3D_precomp[~dynamic_mask] if cov3D_precomp is not None else None
            )
        
        result_dict.update({
            "render_d": rendered_image_d,
            "depth_d":depth_d,
            # "visibility_filter_d" : radii_d > 0,
            "render_s": rendered_image_s,
            "depth_s":depth_s,
            # "visibility_filter_s" : radii_s > 0,
            })
        
    if return_semantic_decomposition:
        semantic_img_dict = {}
        semantic_depth_dict = {}
        for seman_cat in [THING.STATIC_OBJECT, THING.DYNAMIC_OBJECT, THING.VEHICLE, THING.ROAD, THING.SKY]:
            mask = pc._thing_map == seman_cat
            semantic_img_dict[seman_cat], _, semantic_depth_dict[seman_cat] = rasterizer(
                means3D = means3D_final[mask],
                means2D = means2D[mask],
                shs = shs_final[mask] if shs_final is not None else None,
                colors_precomp = colors_precomp[mask] if colors_precomp is not None else None, # [N,3]
                opacities = opacity[mask],
                scales = scales_final[mask],
                rotations = rotations_final[mask],
                cov3D_precomp = cov3D_precomp[mask] if cov3D_precomp is not None else None)
        result_dict['semantic_img_dict'] = semantic_img_dict
        result_dict['semantic_depth_dict'] = semantic_depth_dict

    if return_road_sky:
        assert not return_semantic_decomposition
        semantic_img_dict = {}
        semantic_depth_dict = {}
        for seman_cat in [THING.ROAD, THING.SKY]:
            mask = pc._thing_map == seman_cat
            semantic_img_dict[seman_cat], _, semantic_depth_dict[seman_cat] = rasterizer(
                means3D = means3D_final[mask],
                means2D = means2D[mask],
                shs = shs_final[mask] if shs_final is not None else None,
                colors_precomp = colors_precomp[mask] if colors_precomp is not None else None, # [N,3]
                opacities = opacity[mask],
                scales = scales_final[mask],
                rotations = rotations_final[mask],
                cov3D_precomp = cov3D_precomp[mask] if cov3D_precomp is not None else None)
        flat_mask = (pc._thing_map == THING.ROAD) | (pc._thing_map == THING.SKY)
        mask = ~flat_mask
        if 'coarse' in stage:
            mask = mask & (~pc._deformation_table)
        semantic_img_dict['other'], _, semantic_depth_dict['other'] = rasterizer(
                means3D = means3D_final[mask],
                means2D = means2D[mask],
                shs = shs_final[mask] if shs_final is not None else None,
                colors_precomp = colors_precomp[mask] if colors_precomp is not None else None, # [N,3]
                opacities = opacity[mask],
                scales = scales_final[mask],
                rotations = rotations_final[mask],
                cov3D_precomp = cov3D_precomp[mask] if cov3D_precomp is not None else None)
        result_dict['semantic_img_dict'] = semantic_img_dict
        result_dict['semantic_depth_dict'] = semantic_depth_dict
        
    if return_dynamic_init:
        mask = pc._thing_map != THING.VEHICLE
        result_dict['non_vehicle_rgb'], _, result_dict['non_vehicle_depth'] = rasterizer(
                means3D = means3D_final[mask],
                means2D = means2D[mask],
                shs = shs_final[mask] if shs_final is not None else None,
                colors_precomp = colors_precomp[mask] if colors_precomp is not None else None, # [N,3]
                opacities = opacity[mask],
                scales = scales_final[mask],
                rotations = rotations_final[mask],
                cov3D_precomp = cov3D_precomp[mask] if cov3D_precomp is not None else None)
    if render_dyn_acc and 'fine' in stage:
        # dynamic_points = np.sum(dynamic_mask).item()
        dyn_color = torch.cat([deformation_point, deformation_point ,deformation_point], dim=-1).float()
        dyn_acc, _, _ = rasterizer(
            means3D = means3D_final,
            means2D = means2D,
            shs = None,
            colors_precomp = dyn_color, # [N,3]
            opacities = opacity,
            scales = scales_final,
            rotations = rotations_final,
            cov3D_precomp = cov3D_precomp if cov3D_precomp is not None else None)
        result_dict['dynamic_acc'] = dyn_acc
        
    if return_dx and "fine" in stage and deformation_point.sum().item() > 0:
        # TODO REMOVE VEHICLE DX
        result_dict.update({"dx": dx})
        result_dict.update({'dshs' : dshs})
    else:
        result_dict.update({"dx": None})
        result_dict.update({'dshs' : None})

    return result_dict
