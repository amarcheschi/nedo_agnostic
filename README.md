# NeDO Physics for Blender on any GPU

Import a `rollout.npz` or simulate your own garment on a WebGPU adapter. The add-on runs this branch's [NeDO](https://github.com/zhojyu/nedo) solver in a separate Python process. Playback uses native Blender Mesh Cache modifiers, not Python frame handlers. Baking is offline, not real-time. No CUDA, ROCm or PyTorch installation is needed.

## Install the extension (Blender 4.2 or newer)

1. Download the ZIP for your platform (`nedo_physics-windows-x64.zip`, `nedo_physics-macos-arm64.zip`, or `nedo_physics-linux-x64.zip`) from the [latest GitHub Release](../../releases/latest). **Do not install the whole repository ZIP.**
2. In Blender, open **Edit → Preferences → Add-ons → ▾ → Install from Disk**, select the downloaded ZIP without unzipping it, and enable **NeDO Physics**. All Python dependencies (`nedo_agnostic`, `wgpu`, `scipy`, `PyYAML`, `trimesh`) are bundled inside — no separate Python environment is needed.
3. Save the `.blend` so `//nedo_cache/` points to a directory next to it, or choose an absolute cache directory. In Object Mode, hover over the 3D Viewport and press **N → NeDO**.

### Quick test: verify the extension works

1. In Blender's **N → NeDO** sidebar, click **List GPUs** and confirm your WebGPU adapter appears. Set **Adapter** to its index (e.g. `0`), or leave `-1` for automatic selection.
2. Run a quick pin-and-drop bake following **Bake a first garment** below (a subdivided plane with two pinned corners, frames 1–12 at 30 fps, **Self contact** Off).
3. You can also test the CLI directly from a terminal (without Blender) if you have a local Python environment:
   ```powershell
   .\.venv\Scripts\python.exe -I -m nedo_agnostic --scene cloth --steps 30 --stride 2 --output outputs/test_cloth
   ```
   That generates `outputs/test_cloth/rollout.npz`, which you can import into Blender via **File → Import → NeDO Rollout (.npz)** (or **Import rollout.npz** in the sidebar).

The importer converts Y-up metres to Blender's Z-up scene units and interpolates the saved `times` at the scene FPS, starting at the scene start frame. Reimport if you change the FPS. The last pose is held if the last interval is shorter than one frame. NPZ imports reconstruct triangle surfaces, not UVs, materials or a rig.

## Optional: use a custom external Python (developers only)

The release ZIPs work out of the box using Blender's own Python (leave **Solver Python** blank). If you are building from source without bundled wheels or want to use a separate environment, run these commands **in this branch's repository folder** with a 64-bit Python 3.10+:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -I -m nedo_agnostic --list-adapters
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"
```

On Linux, substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. In **Preferences → Add-ons → NeDO Physics**, expand the entry and set **Solver Python** to the absolute executable path printed above, not a folder or command. Use a trusted installation. The add-on runs Python in isolated mode, so simply having the solver source in your current folder is not sufficient. Reinstall after updating the branch; developers can use `pip install -e .` instead.

In the sidebar click **List GPUs** and set **Adapter** to the number beside your GPU (for example `0` for the Radeon RX 5700 XT if listed first). `-1` means automatic selection. The solver's adapter is independent of the Cycles device.

## Bake a first garment

1. Start with a plane above the ground. In Edit Mode subdivide it several times, select just two corner vertices and assign them to a vertex group named `Pins`. Return to Object Mode.
2. Set a short **scene** range, e.g. frames 1–12 at 30 fps. Choose the plane as **Garment**, `Pins` as **Fixed pins** and leave **Body** empty. Set **Self contact** to Off for a simple test. Defaults: 300 physics steps/s, 5 iterations per step, save every 2 steps.
3. Click **Bake Simulation**. Blender samples the geometry first, then launches the external solver. You can cancel during the solve. Do not change the FPS, frame range or scale mid-bake. Loading another file or undoing cancels the job. Only one bake runs at a time.
4. When the new NeDO collection appears, hide the original plane in the viewport **and render**. Scrub the timeline. The pins should stay fixed while the rest falls. The original is never overwritten. Add Subdivision Surface or Solidify **after** NeDO Playback on the result, not before simulation.

### Character animation and constraints

- **Garment** uses its evaluated surface at the start frame as rest geometry. Use a single thin, connected or already sewn mesh, with no loose vertices or zero-area faces. The simulation triangulates it; the playback copy retains the evaluated garment's polygon layout, mesh materials and UVs. Deformation modifiers on the garment are sampled only at the start.
- **Body** is an optional mesh evaluated at each scene frame, including animation, armature and shape keys. Keep vertex order and topology fixed. Use outward-facing normals, consistent units and a non-intersecting starting pose. The solver interpolates poses between frames. Without coupling, the original animated object remains the visible body.
- **Fixed pins** are locked to initial world coordinates. **Attachments** follow the nearest initial body triangle, preserving the initial offset in its local frame. Any positive group weight selects a vertex; weights are not stiffness values. Groups must not overlap. Use attachment stiffness to adjust how tightly they follow.
- **Self contact** can be Off, Discrete, or DAT (motion limiting plus contacts). **Deformable body** requires a body and DAT. It solves the animated membrane together with the garment and produces a second playback mesh. Hide the original character for viewing that result. This body copy has geometry only.
- **Fabric & environment** controls density, stretch, area, bending, friction, contact radius, downward gravity and an optional horizontal ground plane. Distances are metres; the exporter uses scene unit scale. Small radii and fast motion can require more physics steps. Increasing **Save every N steps** reduces stored samples, not the number of physics steps. Five iterations is a preview setting, not the original Kick preset's 40.

### Cache and troubleshooting

Each bake gets its own `nedo-*` folder. Keep the `.mdd` files with your `.blend` for playback and rendering. `rollout.npz` can be imported again. **Remove Last Playback** removes the most recent generated objects, not source meshes or files. Delete unused cache folders manually only when no project uses them. Large scenes can use significant RAM and disk: positions alone take 12 bytes per vertex per saved sample. Export and cache creation run on Blender's main thread and can briefly pause the UI.

- **No module named nedo_agnostic** or **unrecognized arguments: --progress**: install this branch with the same Python selected in preferences. Test with `-I -m nedo_agnostic --help`.
- **Bake failed**: check `solver.log` in the latest cache folder. Check GPU drivers, adapter index, vertex groups, face winding and available storage. A bake folder contains `scene.yaml`, `garment.npz` and optionally `body.npz`. From that folder you can rerun the selected Python with `-I -m nedo_agnostic --config scene.yaml --progress --output retry` (add the same `--adapter` and `--floor` if used).
- **Mesh looks doubled**: hide the original and previous results. Do not reorder playback vertices. For a new bake, use the original source.
- This version supports one garment and one optional body per bake. It does not generate sewing patterns, reconstruct rigs, install drivers, or bundle a solver executable.

## Development and checks

`blender/nedo_physics/` is the extension. `bridge.py` samples Blender data, `jobs.py` manages the external process, and `cache.py` converts timestamps and writes big-endian MDD. The CLI accepts `--progress` and `body: false` in garment plans for scenes without colliders. Existing command-line simulations remain available.

```sh
python -m unittest discover -s tests -v
python blender/package.py
blender --command extension validate dist/nedo_physics.zip
```

For a real integration check in a disposable Python environment with a compatible `bpy` wheel and WebGPU adapter, install this branch and `bpy`, then run `python blender/smoke_test.py`. The test creates temporary objects and runs the solver. Do not run it in a working Blender scene. The extension is GPL-3.0-or-later (see `blender/nedo_physics/LICENSE`); the separate solver retains its repository license.

## Benchmarks

Measured on:

- **CPU:** AMD Ryzen 5 1500X Quad-Core Processor (4 cores / 8 threads, x86-64 AVX2)
- **GPU:** AMD Radeon RX 5700 XT (DiscreteGPU, 8 GB), WebGPU via Vulkan, AMD proprietary driver 24.9.1
- **OS / runtime:** Windows 10 10.0.19045, Python 3.13.1, NumPy 2.1.3, Blender 5.3.1

### Equitable comparison: `nedo_agnostic` (WebGPU) vs `Ni-zav/nedo-blender` (Native C99)

Both optimized implementations ran on the **same generated flat cloth grids**, with identical rest vertices, faces, pinned flags, `dt = 1/240 s`, `iterations = 5`, `density = 0.2`, `tri_ke = 10`, `tri_ka = 20`, `edge_ke = 0.001`, `friction = 0.6`, `damping = 0`, `gravity = 9.81`, `contact_radius = 0.015`, warmup and step count. The C99 backend (`Native C99 + Win32 ThreadPool + AVX2/FMA GEMM`) comes from the `nedo-blender` v1.6.2 native accelerator wheel. Results are mean **ms per physics substep**; all runs ended finite.

No self-collision / DAT (`compare_all_same.py`, 10 steps):

| Case | Vertices | Triangles | nedo-blender Native C99 | nedo_agnostic WebGPU | WebGPU speedup |
|---|---:|---:|---:|---:|---:|
| 1K | 1,024 | 1,922 | 24.22 ms | 3.79 ms | 6.4× |
| 5K | 5,041 | 9,800 | 105.06 ms | 4.62 ms | 22.7× |
| 10K | 10,000 | 19,602 | 199.94 ms | 7.62 ms | 26.2× |
| 25K | 24,964 | 49,298 | 528.21 ms | 16.96 ms | 31.1× |
| 50K | 50,176 | 99,458 | 1085.56 ms | 32.50 ms | 33.4× |

Self-collision + DAT (`compare_all_same.py --dat --steps 6`, 6 steps):

| Case | Vertices | nedo-blender Native C99 | nedo_agnostic WebGPU | WebGPU speedup |
|---|---:|---:|---:|---:|
| 1K | 1,024 | 25.97 ms | 7.95 ms | 3.3× |
| 5K | 5,041 | 123.62 ms | 13.30 ms | 9.3× |
| 10K | 10,000 | 236.77 ms | 21.86 ms | 10.8× |
| 25K | 24,964 | 1139.67 ms | 93.46 ms | 12.2× |
| 50K | 50,176 | 2235.05 ms | 280.63 ms | 8.0× |

Without contact, the GPU's advantage grows with mesh size up to **33×** at 50K vertices. With DAT + self-contact, the pair-traversal kernels dominate and the speedup settles at **3–12×**.

### Real scenes: `nedo_agnostic` (WebGPU) vs Blender's built-in Cloth (CPU)

Official `zhojyu/nedo` example scenes from `nedo-examples.zip`, using the same garment mesh, triangles, animated `body.npz` trajectory, and simulated duration (`dt = 1/300 s`, 10 steps per 30 fps frame, 6 frames = 50 physics steps; Blender Cloth `quality = 10`, `mass = 0.2`, matching stiffness and gravity, attachment vertices pinned, animated Collision body driven directly from `body.npz`). Results are **ms per simulated frame** (`compare_real_scenes.py`, `real_scenes_results.json`):

| Scene | Garment verts | Body verts | Blender Cloth (CPU) | nedo_agnostic (WebGPU) | WebGPU speedup |
|---|---:|---:|---:|---:|---:|
| jump | 8,410 | 6,890 | 800.77 ms | 109.11 ms (10.91 ms/step) | 7.3× |
| franka | 6,436 | 1,248 | 165.74 ms | 68.96 ms (6.90 ms/step) | 2.4× |
| rumba | 15,656 | 12,814 | 616.19 ms | 155.31 ms (15.53 ms/step) | 4.0× |
| ballet | 20,832 | 6,890 | 1090.08 ms | 189.76 ms (18.98 ms/step) | 5.7× |
| basketball | 20,969 | 6,892 | 717.23 ms | 196.26 ms (19.63 ms/step) | 3.6× |
| two-layers | 23,059 | 6,890 | 830.64 ms | 213.79 ms (21.38 ms/step) | 3.9× |
| breakdancing | 14,024 | 6,892 | 466.42 ms | 136.46 ms (13.65 ms/step) | 3.4× |
| kick | 30,464 | 14,352 | 1249.10 ms | 249.11 ms (24.91 ms/step) | 5.0× |

These are wall-clock comparisons of two different physics models at matched geometry, collider motion and substep rate — Blender Cloth is CPU-only and has no learned optimizer, attachment constraints or DAT, so this measures solve time on the same scenes rather than physical equivalence.
