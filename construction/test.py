import open3d as o3d

path='/home/smmg/AAM/data/runs/20261109_153637/inspection_001/construction/coarse_scan/coarse_fuse.pcd'
path1 = '/home/smmg/AAM/data/runs/20261109_153637/inspection_001/construction/fine_scan/fine_fuse.pcd'
pcd = o3d.io.read_point_cloud(path1)
o3d.visualization.draw_geometries([pcd])