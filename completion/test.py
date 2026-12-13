import open3d as o3d
import numpy as np

model_path = '/home/smmg/AAM/data/runs/20261021_132724/inspection_001/completion/depression/model.pcd'
finefuse = '/home/smmg/AAM/data/runs/20261021_132724/inspection_001/construction/fine_scan/fine_fuse.pcd'

model_pcd = o3d.io.read_point_cloud(model_path)
finefuse_pcd = o3d.io.read_point_cloud(finefuse)
o3d.visualization.draw_geometries([ finefuse_pcd, model_pcd ])