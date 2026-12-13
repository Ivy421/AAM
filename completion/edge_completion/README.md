# Edge completion migration

This directory contains byte-for-byte copies of the edge-completion test scripts.
They are kept as a reference implementation and should not be edited for formal
path or data-contract changes.

Run the formal integration entry point from the repository:

```powershell
python e:\HKUSTGZ\AAM\completion\edge_completion_pipeline.py
```

Optional parameters:

```powershell
python e:\HKUSTGZ\AAM\completion\edge_completion_pipeline.py `
  --pcd E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_fuse.pcd `
  --fine-result E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_point_result.npz `
  --output-dir E:\HKUSTGZ\AAM\construction\data\completion_result\depression `
  --mesh
```

The formal runner:

- overrides only module-level data-path constants in the copied test scripts;
- disables interactive test visualizations;
- preserves test-stage intermediates under the formal output directory;
- writes legacy-compatible `model.pcd`, `meta.npz`, side-plane PCD files,
  `top_plane.pcd`, and `top_defect_margin.*`;
- optionally runs the existing `mesh_generation.py` to generate the STL outputs.
