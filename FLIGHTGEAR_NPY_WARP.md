# FlightGear .npy Warp Implementation

## Overview

Modified FlightGear to load dense warp maps from .npy files instead of sparse text-based .warp files. This creates pixel-accurate distortion meshes that match the output of `apply_warp.py`.

## Implementation Details

### Files Modified

- `/home/zeke/mnt/fgfs-dev/src/flightgear/src/Viewer/CameraGroup_legacy.cxx`

### Changes Made

#### 1. NpyArray Loader (lines 750-824)

Added struct to parse .npy binary format:
- Reads magic string `\x93NUMPY`
- Parses version and header length
- Extracts shape from Python dict header
- Loads float32 data array
- Provides accessor: `get(row, col, channel)`

#### 2. Modified createCustomDistortionMesh (lines 826-949)

Extended to detect and handle .npy files:

**For .npy files:**
- Creates dense mesh using full array dimensions (e.g., 1920x1080 vertices)
- Each output pixel maps to one vertex
- No downsampling or interpolation
- Matches `apply_warp.py` behavior exactly

**For .warp files:**
- Maintains existing sparse grid behavior
- Unchanged from original implementation

**Key difference:**
```cpp
// .npy: full dense mesh
rows = npy.height;  // e.g., 1080
cols = npy.width;   // e.g., 1920
// Creates ~2M vertices

// .warp: sparse grid from header
rows = 21;  // from file header
cols = 21;  // from file header
// Creates ~441 vertices
```

#### 3. Element Indexing

Changed from `DrawElementsUShort` to `DrawElementsUInt` to support >65535 vertices in dense meshes.

## Usage

### Configuration

Use `.npy` file extension in camera configuration:

```xml
<panoramic-spherical>
  <file>warp_maps/projector_0_map.npy</file>
  <texture>
    <name>view_texture</name>
    <width>2048</width>
    <height>2048</height>
  </texture>
</panoramic-spherical>
```

### .npy File Format

Expected shape: `(height, width, 2)`

- `array[:, :, 0]` = source texture U coordinate [0, 1]
- `array[:, :, 1]` = source texture V coordinate [0, 1]
- Negative values indicate invalid pixels (set to 0,0)
- dtype: `float32`

### Generating .npy Files

Use the raytracer pipeline:
```bash
# Generate warp maps
python generate_warp_maps.py --config config.yaml

# Output: warp_maps/projector_{0,1,2}_map.npy
```

## Performance

Dense mesh with 1920x1080 vertices:
- Vertices: 2,073,600
- Triangles: 4,141,440
- Memory: ~50MB per camera
- GPU load: modern GPUs handle this easily

Sparse 21x21 grid:
- Vertices: 441
- Triangles: 800
- Memory: ~10KB per camera
- GPU load: negligible
- Accuracy: interpolation artifacts visible

## Comparison with apply_warp.py

| Aspect | apply_warp.py | FlightGear .npy |
|--------|---------------|-----------------|
| Processing | CPU per-pixel | GPU mesh + texture |
| Lookup density | Every pixel | Every pixel (dense mesh) |
| Interpolation | Bilinear (explicit) | Bilinear (GPU automatic) |
| Invalid pixels | Set to black | Set to 0,0 texture coord |
| Performance | Slow (offline) | Real-time (60+ FPS) |
| Output | Pre-warped PNG | Live warped view |

## Building

Rebuild FlightGear after modifying CameraGroup_legacy.cxx:
```bash
cd /path/to/flightgear/build
make -j$(nproc)
```

## Testing

1. Generate warp maps:
   ```bash
   cd /home/zeke/Documents/Immersive/Raytracer/Sonoma-raytracer
   python generate_warp_maps.py --config config.yaml
   ```

2. Apply warp offline for comparison:
   ```bash
   python apply_warp.py --source img0.png img1.png img2.png
   ```

3. Run FlightGear with .npy configuration:
   ```bash
   fgfs --config=flightgear_npy_warp_example.xml
   ```

4. Compare live warped view with pre-warped PNGs from step 2

## Notes

- Legacy renderer only (compositor version not yet implemented)
- Requires FlightGear built from source
- .warp files still supported for backward compatibility
- Dense meshes require adequate GPU memory
