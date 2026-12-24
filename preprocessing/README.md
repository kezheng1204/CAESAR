# Export SphereFormer features for SemanticKITTI

Install the [official SphereFormer implementation](https://github.com/dvlab-research/SphereFormer) and its dependencies in a separate environment. Download the SemanticKITTI checkpoint from the SphereFormer project. Run the exporter from the root of your SphereFormer checkout with that directory on the Python import path.

```sh
PYTHONPATH="$PWD" python /path/to/caesar/preprocessing/export_sphereformer_kitti.py \
  --config config/semantic_kitti/semantic_kitti_unet32_spherical_transformer.yaml \
  --weights /path/to/SEMANTICKITTI_CHECKPOINT.pth \
  --kitti-root /path/to/KITTI_ROOT \
  --output-root /path/to/FEATURES_ROOT
```

The exporter reads raw Velodyne scans from sequences 00–07 and writes one row per SphereFormer input voxel. Each row contains three XYZ coordinates, 19 class logits, and 32 feature values in little-endian float32 format. Each scan is written to `FEATURES_ROOT/sequences/NN/sphere32/FFFFFF.bin`, where `NN` is the sequence ID and `FFFFFF` is the frame ID. CAESAR training uses the features for sequences 00–05.
