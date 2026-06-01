# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
os.environ["PYOPENGL_PLATFORM"] = "egl"
# os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import pyrender
import trimesh
import numpy as np
import decord
import imageio
from tqdm import tqdm


def render_overlay(image_bg, vertices, faces, focal_length, camera_center, opacity=0.95):
    """
    Renders mesh overlay using Pyrender instead of PyTorch3D.
    
    Args:
        image_bg: (H, W, 3) numpy array, background image
        vertices: (N, 3) numpy array, mesh vertices in camera coordinates
        faces: (F, 3) numpy array, mesh faces
        focal_length: (2,) float, [fx, fy]
        camera_center: (2,) float, [cx, cy]
    """
    H, W, _ = image_bg.shape

    # 1. Create a Trimesh object
    mesh = trimesh.Trimesh(vertices, faces)
    # Apply some color/material
    mesh.visual.vertex_colors = np.array([200, 200, 250, 255])  # Light blue

    # 2. Convert to Pyrender mesh
    mesh_pyrender = pyrender.Mesh.from_trimesh(mesh)

    # 3. Create Scene
    scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[0.3, 0.3, 0.3])
    scene.add(mesh_pyrender)

    # 4. Define Camera
    # Pyrender uses a standard OpenGL camera coordinate system (y-up, -z forward).
    # If your verts are in OpenCV convention (y-down, +z forward), you might need to rotate the camera node.
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length[0], fy=focal_length[1],
        cx=camera_center[0], cy=camera_center[1]
    )
    # Create a camera pose (Identity if vertices are already in cam space, 
    # but often requires a 180 deg rotation around X to match OpenCV vs OpenGL conventions)
    camera_pose = np.eye(4)
    camera_pose[1, 1] *= -1
    camera_pose[2, 2] *= -1
    
    scene.add(camera, pose=camera_pose)

    # 5. Add Light (Directional light attached to camera)
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
    scene.add(light, pose=camera_pose)

    # 6. Offscreen Render
    r = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)
    color, depth = r.render(scene, flags=pyrender.RenderFlags.RGBA)
    r.delete() # free OpenGL context

    # 7. Overlay on original image
    valid_mask = color[:, :, 3] > 0
    overlay_image = image_bg.copy()
    
    # Alpha blend
    overlay_image[valid_mask] = (
        opacity * color[valid_mask, :3] + 
        (1 - opacity) * image_bg[valid_mask]
    ).astype(np.uint8)

    return overlay_image


def render_video_overlay(video_path, output_path, verts_list, faces, focal_length):
    """
    Args:
        video_path (str): Path to input video.
        output_path (str): Path to save output video.
        verts_list (np.array): Shape (T, N, 3) - Vertices for every frame.
        faces (np.array): Shape (F, 3) - Static faces.
        focal_length (tuple): (fx, fy)
    """
    
    # 1. Initialize Video Reader
    # ctx=decord.cpu(0) is standard. Use decord.gpu(0) if you have NVDEC and want extreme speed.
    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    total_frames = len(vr)
    
    # Sanity check: Ensure we have enough geometry for the video
    if len(verts_list) != total_frames:
        print(f"Warning: Video has {total_frames} frames but we have {len(verts_list)} meshes.")
        # Clamp to the shorter length
        total_frames = min(total_frames, len(verts_list))

    # Get dimensions from the first frame
    H, W, _ = vr[0].shape
    camera_center = (W / 2.0, H / 2.0)

    # 2. Setup Video Writer (ImageIO is often easier/cleaner than CV2)
    writer = imageio.get_writer(output_path, fps=vr.get_avg_fps(), macro_block_size=None)

    # 3. Initialize Renderer Context
    with VideoOverlayRenderer(W, H, focal_length, camera_center) as renderer:
        
        # 4. Loop with Index
        print(f"Rendering video overlay to {output_path}...")
        for i in tqdm(range(total_frames)):
            
            # A. Get Image Data
            # decord returns a generic NDArray, convert to numpy
            frame_rgb = vr[i].asnumpy()
            
            # B. Get Geometry Data for this frame
            verts_frame = verts_list[i]
            
            # C. Render Overlay
            output_frame = renderer.render_frame(frame_rgb, verts_frame, faces)
            
            # D. Write to file
            writer.append_data(output_frame)

    writer.close()


def render_world_space(output_path, verts_list, faces):
    renderer = WorldSpaceRenderer()
    renderer.render_video(output_path, verts_list, faces)


def checkerboard_geometry(length=12.0, color0=[0.8, 0.9, 0.9], color1=[0.6, 0.7, 0.7], 
                          tile_width=0.5, alpha=1.0, up="y", c1=0.0, c2=0.0):
    assert up == "y" or up == "z"
    color0 = np.array(color0 + [alpha])
    color1 = np.array(color1 + [alpha])
    radius = length / 2.0
    num_rows = num_cols = max(2, int(length / tile_width))
    
    vertices = []
    vert_colors = []
    faces = []
    
    # Generate grid
    for i in range(num_rows):
        for j in range(num_cols):
            u0, v0 = j * tile_width - radius, i * tile_width - radius
            
            # Create 4 vertices for this tile
            us = np.array([u0, u0, u0 + tile_width, u0 + tile_width])
            vs = np.array([v0, v0 + tile_width, v0 + tile_width, v0])
            zs = np.zeros(4)
            
            if up == "y":
                cur_verts = np.stack([us, zs, vs], axis=-1)
                cur_verts[:, 0] += c1
                cur_verts[:, 2] += c2
            else:
                cur_verts = np.stack([us, vs, zs], axis=-1)
                cur_verts[:, 0] += c1
                cur_verts[:, 1] += c2

            # Create 2 triangles (faces)
            cur_faces = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int64)
            cur_faces += 4 * (i * num_cols + j) # Offset indices
            
            # Determine color
            use_color0 = (i % 2 == 0 and j % 2 == 0) or (i % 2 == 1 and j % 2 == 1)
            cur_color = color0 if use_color0 else color1
            cur_colors = np.array([cur_color] * 4) # Assign to all 4 verts

            vertices.append(cur_verts)
            faces.append(cur_faces)
            vert_colors.append(cur_colors)

    # Concatenate
    vertices = np.concatenate(vertices, axis=0).astype(np.float32)
    faces = np.concatenate(faces, axis=0).astype(np.int32)
    vert_colors = np.concatenate(vert_colors, axis=0)
    
    # Convert float colors (0.0-1.0) to uint8 (0-255) for Trimesh
    vert_colors = (vert_colors * 255).astype(np.uint8)

    return vertices, faces, vert_colors


class VideoOverlayRenderer:
    def __init__(self, viewport_width, viewport_height, focal_length, camera_center):
        """
        Initializes the OpenGL context once.
        
        Args:
            viewport_width (int): Width of the video.
            viewport_height (int): Height of the video.
            focal_length (tuple): (fx, fy)
            camera_center (tuple): (cx, cy)
        """
        self.H = viewport_height
        self.W = viewport_width
        
        # 1. Initialize the heavy Renderer ONCE
        self.renderer = pyrender.OffscreenRenderer(
            viewport_width=self.W, 
            viewport_height=self.H
        )
        
        # 2. Setup static camera parameters
        # (Assuming intrinsics don't change during the video)
        self.camera = pyrender.IntrinsicsCamera(
            fx=focal_length[0], fy=focal_length[1],
            cx=camera_center[0], cy=camera_center[1]
        )
        
        # Standard camera pose (fixing the coordinate system swap)
        # OpenGL: -z forward, y up
        # OpenCV: +z forward, y down
        self.camera_pose = np.eye(4)
        self.camera_pose[1, 1] *= -1
        self.camera_pose[2, 2] *= -1

        # 3. Setup static lighting
        self.light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)

    def render_frame(self, image_bg, vertices, faces, opacity=0.95):
        """
        Renders a single frame. This part is fast because the context exists.
        """
        # Create the mesh for this frame
        mesh_tm = trimesh.Trimesh(vertices, faces)
        mesh_tm.visual.vertex_colors = np.array([200, 200, 250, 255])
        mesh = pyrender.Mesh.from_trimesh(mesh_tm)

        # Build a lightweight scene graph for this frame
        scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[0.3, 0.3, 0.3])
        
        # Add nodes
        scene.add(mesh)
        scene.add(self.camera, pose=self.camera_pose)
        scene.add(self.light, pose=self.camera_pose)

        # Render
        color, _ = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)

        # Overlay logic
        valid_mask = color[:, :, 3] > 0
        overlay_image = image_bg.copy()
        
        overlay_image[valid_mask] = (
            opacity * color[valid_mask, :3] + 
            (1 - opacity) * image_bg[valid_mask]
        ).astype(np.uint8)

        return overlay_image

    def close(self):
        """Free OpenGL resources."""
        if self.renderer is not None:
            self.renderer.delete()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class WorldSpaceRenderer:
    def __init__(self, viewport_width=1024, viewport_height=1024, raymond_lighting=True):
        self.W = viewport_width
        self.H = viewport_height
        
        # Initialize Renderer
        self.renderer = pyrender.OffscreenRenderer(viewport_width=self.W, viewport_height=self.H)
        
        # Create Scene
        self.scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0], ambient_light=[0.3, 0.3, 0.3])
        
        # Create floor: get geometry, then create mesh
        f_verts, f_faces, f_colors = checkerboard_geometry(length=20.0, tile_width=0.5)
        floor_mesh_tm = trimesh.Trimesh(vertices=f_verts, faces=f_faces, vertex_colors=f_colors, process=False)
        floor_mesh_pr = pyrender.Mesh.from_trimesh(floor_mesh_tm, smooth=False)
        self.scene.add(floor_mesh_pr)
       
        # Setup Camera Node
        self.camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0) 
        self.camera_node = self.scene.add(self.camera, pose=np.eye(4))

        # Studio lights attached to the camera
        light_nodes = self._create_studio_lights()
        for node in light_nodes:
            self.scene.add_node(node, parent_node=self.camera_node)
        
        # Raymond Lights
        if raymond_lighting:
            light_nodes = self._create_raymond_lights()
            for node in light_nodes:
                self.scene.add_node(node, parent_node=self.camera_node)

    def _create_studio_lights(self):
        """
        Creates a 'Studio' lighting setup that moves with the camera.
        1. Key Light: Bright, slightly offset from camera (good for faces).
        2. Fill Light: Softer, opposite side (fills shadows).
        3. Back Light: High up, separates subject from background.
        """
        nodes = []
        
        # --- Light 1: Key Light (Main Source) ---
        # Positioned slightly to the right and up of the camera
        # Points back towards the subject center
        key_light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=1.0)
        
        # Rotate light to point somewhat parallel to camera view but slightly angled
        # We start with identity (light points down -Z, same as camera view)
        # We rotate it slightly to give definition
        m_key = np.eye(4)
        # No rotation means it acts like a "headlamp" (perfectly front-lit)
        # Let's give it a tiny angle so it's not totally flat
        nodes.append(pyrender.Node(light=key_light, matrix=m_key))

        # --- Light 2: Fill Light (Softens Shadows) ---
        # Lower intensity, slightly different angle
        fill_light = pyrender.DirectionalLight(color=[1.0, 0.9, 0.9], intensity=1.0)
        m_fill = np.eye(4)
        # We can rotate this one to come from the left slightly if we wanted, 
        # but a second headlamp works well for general visualization.
        nodes.append(pyrender.Node(light=fill_light, matrix=m_fill))

        return nodes

    def _create_raymond_lights(self):
        thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
        phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])
        nodes = []
        for phi, theta in zip(phis, thetas):
            xp = np.sin(theta) * np.cos(phi)
            yp = np.cos(theta)
            zp = np.sin(theta) * np.sin(phi)
            z = np.array([xp, yp, zp])
            z = z / np.linalg.norm(z)
            x = np.array([-z[1], z[0], 0.0])
            if np.linalg.norm(x) == 0: x = np.array([1.0, 0.0, 0.0])
            x = x / np.linalg.norm(x)
            y = np.cross(z, x)
            matrix = np.eye(4)
            matrix[:3, :3] = np.c_[x, y, z]
            nodes.append(pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=1.0),
                matrix=matrix
            ))
        return nodes

    def _get_look_at_matrix(self, eye, target, up=np.array([0, 1, 0])):
        z_axis = eye - target
        z_axis = z_axis / np.linalg.norm(z_axis)
        x_axis = np.cross(up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        mat = np.eye(4)
        mat[:3, 0] = x_axis
        mat[:3, 1] = y_axis
        mat[:3, 2] = z_axis
        mat[:3, 3] = eye
        return mat

    def render_video(self, output_path, verts_list, faces, fps=30, smooth_factor=0.03):
        # smooth factor: the lower the smoother the camera motion
        writer = imageio.get_writer(output_path, fps=fps)
        
        # Camera smoothing config
        # Isometric-ish view: Side, Up, Front
        relative_offset = np.array([2.5, 2.0, 2.5]) 
        current_center = np.mean(verts_list[0], axis=0)
        smooth_center = current_center

        # Human Material
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.3, 0.3, 0.9, 1.0], 
            metallicFactor=0.0,
            roughnessFactor=0.5
        )

        mesh_node = None

        print(f"Rendering world-space motion to {output_path}...")
        for i in tqdm(range(len(verts_list))):
            verts = verts_list[i]
            
            # Update Human Mesh
            if mesh_node is not None:
                self.scene.remove_node(mesh_node)
            
            mesh_tm = trimesh.Trimesh(vertices=verts, faces=faces)
            mesh = pyrender.Mesh.from_trimesh(mesh_tm, material=material)
            mesh_node = self.scene.add(mesh)
            
            # Update Camera (Smooth Follow)
            target_center = np.mean(verts, axis=0)
            smooth_center = smooth_factor * target_center + (1 - smooth_factor) * smooth_center
            
            cam_pos = smooth_center + relative_offset
            look_target = smooth_center + np.array([0, 0, 0])
            
            cam_pose = self._get_look_at_matrix(cam_pos, look_target)
            self.scene.set_pose(self.camera_node, pose=cam_pose)

            # Render
            color, _ = self.renderer.render(self.scene)
            writer.append_data(color)

        writer.close()
        self.renderer.delete()