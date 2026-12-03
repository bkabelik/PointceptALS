import os
import argparse
import numpy as np
import json
from plyfile import PlyData
from tqdm import tqdm
from scipy.interpolate import NearestNDInterpolator, LinearNDInterpolator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

def scan_single_file(file_path):
    try:
        plydata = PlyData.read(file_path)
        data = plydata.elements[0].data
        intensity_sample = np.array(data['intensity'][::100])
        z_min, z_max = np.min(data['z']), np.max(data['z'])
        return intensity_sample, (z_max - z_min)
    except Exception as e:
        print(f"Error scanning {file_path}: {e}")
        return None, None

def get_global_stats(input_path, split="train", max_workers=32):
    print(f"--- Pass 1: Scanning {split} set for Global Statistics ---")
    folder = os.path.join(input_path, split)
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.ply')]
    
    all_intensities, max_hags = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(scan_single_file, f) for f in files]
        for future in tqdm(as_completed(futures), total=len(files), desc="Scanning tiles"):
            ints, hag = future.result()
            if ints is not None:
                all_intensities.append(ints)
                max_hags.append(hag)
                
    intensity_max = np.percentile(np.concatenate(all_intensities), 99.9)
    suggested_z_scale = np.percentile(max_hags, 95) 
    
    print(f"\n[SCAN COMPLETED]")
    print(f"-> Detected Max Intensity (99.9th %): {intensity_max:.2f}")
    print(f"-> Suggested Z-Scale (95th %): {suggested_z_scale:.2f} meters")
    
    print("\nFormat: [IntensityMax] [Z-Scale]")
    print(f"Example: '61430 80' or just press Enter for defaults ({intensity_max:.0f} {suggested_z_scale:.1f})")
    val = input(">> ").strip()
    
    if not val:
        return intensity_max, suggested_z_scale
    parts = val.split()
    if len(parts) == 1:
        return float(parts[0]), suggested_z_scale
    return float(parts[0]), float(parts[1])

def process_single_file(file_name, input_split_path, output_split_path, int_max, z_scale, voxel_size):
    try:
        plydata = PlyData.read(os.path.join(input_split_path, file_name))
        data = plydata.elements[0].data
        # CRITICAL: Keep float64 until AFTER local block centering!
        # Casting UTM coords (~5,440,000 m) to float32 snaps Y to a 0.50m grid!
        points = np.stack([data['x'], data['y'], data['z']], axis=1).astype(np.float64)
        intensity = (data['intensity'].astype(np.float32) / int_max).clip(0, 1).reshape(-1, 1)
        segments = data['sem_class'].astype(np.int64) - 1

        min_x, min_y = float(np.min(points[:, 0])), float(np.min(points[:, 1]))
        max_x, max_y = float(np.max(points[:, 0])), float(np.max(points[:, 1]))
        tile_size = 50.0

        for x_s in np.arange(min_x, max_x, tile_size):
            for y_s in np.arange(min_y, max_y, tile_size):
                mask = (points[:, 0] >= x_s) & (points[:, 0] < x_s + tile_size) & \
                       (points[:, 1] >= y_s) & (points[:, 1] < y_s + tile_size)
                if np.sum(mask) < 500: continue

                c_p, c_i, c_s = points[mask], intensity[mask], segments[mask]

                # Center XY and Z to local block origin in float64 BEFORE voxelizing
                z_ref = float(c_p[:, 2].min())
                local_p = np.empty_like(c_p, dtype=np.float64)
                local_p[:, 0] = c_p[:, 0] - (x_s + 25.0)
                local_p[:, 1] = c_p[:, 1] - (y_s + 25.0)
                local_p[:, 2] = np.clip(c_p[:, 2] - z_ref, 0.0, z_scale)

                # Voxelize in exact local coordinates (0.15m) with centroid averaging
                g_c = np.floor(local_p / voxel_size).astype(np.int64)
                gc_c = np.ascontiguousarray(g_c)
                keys = gc_c.view(np.dtype((np.void, gc_c.dtype.itemsize * 3))).ravel()
                _, first_indices, inverse = np.unique(keys, return_index=True, return_inverse=True)

                counts = np.bincount(inverse).astype(np.float64)
                n_vox = len(first_indices)
                norm_coords = np.empty((n_vox, 3), dtype=np.float32)
                for ax in range(3):
                    norm_coords[:, ax] = (np.bincount(inverse, weights=local_p[:, ax]) / counts).astype(np.float32)

                c_i_avg = (np.bincount(inverse, weights=c_i[:, 0].astype(np.float64)) / counts).reshape(-1, 1).astype(np.float32)

                # Majority-vote semantic label per voxel (cleaner object boundaries than first-point)
                num_classes = 8
                votes = np.zeros((n_vox, num_classes), dtype=np.int32)
                valid_lbl = (c_s >= 0) & (c_s < num_classes)
                if np.any(valid_lbl):
                    np.add.at(votes, (inverse[valid_lbl], c_s[valid_lbl]), 1)
                has_valid = votes.sum(axis=1) > 0
                c_s_vox = np.where(has_valid, np.argmax(votes, axis=1), -1).astype(np.int32)

                tile_folder = os.path.join(output_split_path, f"{file_name[:-4]}_{int(x_s)}_{int(y_s)}")
                os.makedirs(tile_folder, exist_ok=True)
                np.save(os.path.join(tile_folder, "coord.npy"), norm_coords)
                np.save(os.path.join(tile_folder, "strength.npy"), c_i_avg)
                np.save(os.path.join(tile_folder, "segment.npy"), c_s_vox)
        return True
    except Exception as e:
        print(f"Error processing {file_name}: {e}")
        return False

def process_split(split, input_path, output_path, int_max, z_scale, voxel_size, cores):
    print(f"\n--- Pass 2: Processing {split} split (Voxel: {voxel_size}m) ---")
    in_p, out_p = os.path.join(input_path, split), os.path.join(output_path, split)
    os.makedirs(out_p, exist_ok=True)
    files = [f for f in os.listdir(in_p) if f.endswith('.ply')]
    with ProcessPoolExecutor(max_workers=cores) as executor:
        futures = [executor.submit(process_single_file, f, in_p, out_p, int_max, z_scale, voxel_size) for f in files]
        for _ in tqdm(as_completed(futures), total=len(files), desc=f"Processing {split}"): pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", default="/home/fractal01/PointSSM/data/DALESObjects")
    parser.add_argument("--output_path", default="/home/fractal01/PointceptALS/data/DALESObjects_training_data")
    parser.add_argument("--voxel_size", type=float, default=0.15)
    parser.add_argument("--cores", type=int, default=32)
    args = parser.parse_args()
    
    int_max, z_scale = get_global_stats(args.input_path, "train", args.cores)
    process_split("train", args.input_path, args.output_path, int_max, z_scale, args.voxel_size, args.cores)
    process_split("test", args.input_path, args.output_path, int_max, z_scale, args.voxel_size, args.cores)
    
    with open(os.path.join(args.output_path, "meta.json"), "w") as f:
        json.dump({"int_max": float(int_max), "z_scale": float(z_scale), "voxel_size": args.voxel_size}, f)
