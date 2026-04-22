import marimo

__generated_with = "0.23.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Overview
    This analysis evaluates LiDAR scan configurations by examining 3D point distributions within voxelised space. The workflow derives structural metrics describing canopy density and spatial variability using voxel-based aggregation.
    Key outputs:
    •	Voxel density (points per voxel)
    •	Point density (points per m²)
    •	Fuzziness (within-voxel spatial variability)
    •	Height-stratified profiles and rasters.

    A critical principle of this method is that:
    No points are discarded during voxelisation — voxels act purely as spatial indexing units.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Voxel Density & Fuzziness Analysis

    Compares LiDAR scan configurations by analysing how points are distributed through the canopy.

    - **Voxel density** — points per voxel per height bin
    - **Point density** — pts/m² per height bin
    - **Fuzziness** — spatial spread (std dev) of returns within each voxel
    - **Density rasters** — 2D maps of point density per 2 m height slice

    All points are retained throughout — voxels are spatial labels only, nothing is removed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 1 — Imports
    """)
    return


@app.cell
def _():
    import json
    import os
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pdal
    import rasterio
    from rasterio.transform import from_origin

    return Path, from_origin, json, np, os, pdal, plt, rasterio


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 2 — Inputs
    Edit file paths, voxel size, height range, and output directory here.
    """)
    return


@app.cell
def _(np, os):
    FILES = {
        "NS-NR": r"F:\las files\WAACOO0044-NR-NS-clipped_CSF_HAG.laz",
        "NS-R":  r"F:\las files\20250822-WAACOO0044_clipped_CSF_HAG.laz",
        # "EW-R":  r"D:\las files\WAACOO0044-R-EW-clipped_CSF_HAG.laz",
        # "EW-NR": r"D:\las files\WAACOO0044-NR-EW_clipped_CSF_HAG.laz",
    }

    VOX        = 0.1    # voxel edge length (m) — 10 cm cubes
    HAG_MIN    = 0.5    # minimum height above ground to include (m)
    HAG_MAX    = 14.0   # maximum height above ground to include (m)
    BIN_SIZE   = 0.5    # height bin width for profile plots (m)
    RASTER_RES = 1.0    # cell size for density rasters (m)
    CRS        = "EPSG:32751"  # update to match your data
    OUTPUT_DIR = r"F:\las files\density_rasters_V2"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    bins        = np.arange(0, HAG_MAX + BIN_SIZE, BIN_SIZE)
    bin_centres = (bins[:-1] + bins[1:]) / 2

    print(f"Height bins: {len(bin_centres)} bins from {bins[0]} to {bins[-1]} m")
    return (
        CRS,
        FILES,
        HAG_MAX,
        HAG_MIN,
        OUTPUT_DIR,
        RASTER_RES,
        VOX,
        bin_centres,
        bins,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 3 — Compute voxel statistics

    For each file:
    1. Load all points via PDAL
    2. Filter to HAG window (0.5 – 14 m)
    3. Assign every point a voxel address using floor division of X, Y, HAG
    4. Count points per voxel
    5. Compute std dev in X, Y, Z within each voxel
    6. Compute tile area from unique XY columns (for pts/m² later)

    No points are removed — voxels are accounting labels only.
    """)
    return


@app.cell
def _(FILES, HAG_MAX, HAG_MIN, VOX, json, np, pdal):
    def compute_voxel_stats(filepath):
        pipeline = pdal.Pipeline(json.dumps({'pipeline': [{'type': 'readers.las', 'filename': _filepath}]}))  # --- load ---
        pipeline.execute()
        arr = pipeline.arrays[0]
        x = arr['X']
        y = arr['Y']
        z = arr['Z']
        hag = arr['HeightAboveGround']
        mask = (hag >= HAG_MIN) & (hag <= HAG_MAX)
        x, y, z, hag = (x[mask], y[mask], z[mask], hag[mask])
        print(f'  Points in HAG window: {len(x):,}')
        vx = np.floor(x / VOX).astype(np.int32)
        vy = np.floor(y / VOX).astype(np.int32)
        vh = np.floor(hag / VOX).astype(np.int32)  # --- filter to vegetation window ---
        vox_idx = np.vstack((vx, vy, vh)).T
        unique_vox, inverse, counts = np.unique(vox_idx, axis=0, return_inverse=True, return_counts=True)
        print(f'  Occupied voxels:      {len(unique_vox):,}')

        def _std(vals):  # --- assign voxel addresses ---
            s = np.bincount(inverse, weights=vals)  # Each point gets an integer (vx, vy, vh) address.
            mean = s / counts  # Points sharing the same address are in the same voxel.
            s2 = np.bincount(inverse, weights=vals ** 2)
            var = s2 / counts - mean ** 2
            return np.sqrt(np.maximum(var, 0))
        x_std = _std(x)
        y_std = _std(y)
        z_std = _std(z)  # --- group by voxel ---
        xyz_std = np.sqrt(x_std ** 2 + y_std ** 2 + z_std ** 2)
        heights = unique_vox[:, 2].astype(np.float64) * VOX
        xy_cols = np.unique(unique_vox[:, :2], axis=0)
        tile_area_m2 = float(len(xy_cols) * VOX ** 2)
        print(f'  Tile area (voxels):   {tile_area_m2:,.1f} m²')
        return {'counts': counts, 'x_std': x_std, 'y_std': y_std, 'z_std': z_std, 'xyz_std': xyz_std, 'heights': heights, 'tile_area_m2': tile_area_m2}  # --- std dev within each voxel ---
    results = {}  # Uses: var = E[x²] - E[x]²  (computed via bincount for speed)
    for _label, _filepath in FILES.items():  # z_std uses raw Z (correct — measures vertical spread of returns
        print(f'Processing: {_label}')  # within each voxel cube, not terrain-relative height)
        results[_label] = compute_voxel_stats(_filepath)
    print('\nDone.')  # --- voxel heights (HAG of voxel base) ---  # --- tile area from unique XY columns ---  # Used as denominator for pts/m² — consistent across all height bins
    return (results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 4 — Plot: Mean points per voxel vs height
    """)
    return


@app.cell
def _(bin_centres, bins, np, plt, results):
    plt.figure(figsize=(6, 10))
    for _label, _data in results.items():
        _means = []
        for _i in range(len(bins) - 1):
            _m = (_data['heights'] >= bins[_i]) & (_data['heights'] < bins[_i + 1])
            _means.append(float(np.mean(_data['counts'][_m])) if np.any(_m) else 0.0)
        plt.plot(_means, bin_centres, label=_label, linewidth=2)
    plt.xlabel('Mean Points per Voxel')
    plt.ylabel('Height Above Ground (m)')
    plt.title('Voxel Density vs Height')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 5 — Plot: Point density (pts/m²) vs height

    Denominator is the total horizontal area covered by occupied voxels —
    consistent across all height bins so values are comparable.
    """)
    return


@app.cell
def _(bin_centres, bins, np, plt, results):
    plt.figure(figsize=(6, 10))
    for _label, _data in results.items():
        density = []
        area = _data['tile_area_m2']
        for _i in range(len(bins) - 1):
            _m = (_data['heights'] >= bins[_i]) & (_data['heights'] < bins[_i + 1])
            total = int(_data['counts'][_m].sum()) if np.any(_m) else 0
            density.append(total / area if area > 0 else 0.0)
        plt.plot(density, bin_centres, label=_label, linewidth=2)
    plt.xlabel('Point Density (pts/m²)')
    plt.ylabel('Height Above Ground (m)')
    plt.title('Point Density per m² vs Height')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 6 — Plot: Std dev in X, Y, Z vs height (fuzziness components)
    """)
    return


@app.cell
def _(bin_centres, bins, np, plt, results):
    _fig, axs = plt.subplots(1, 3, figsize=(15, 10), sharey=True)
    fields = ('x_std', 'y_std', 'z_std')
    titles = ('Std Dev X (m)', 'Std Dev Y (m)', 'Std Dev Z (m)')
    for _ax, field, title in zip(axs, fields, titles):
        for _label, _data in results.items():
            _means = []
            for _i in range(len(bins) - 1):
                _m = (_data['heights'] >= bins[_i]) & (_data['heights'] < bins[_i + 1])
                _means.append(float(np.mean(_data[field][_m])) if np.any(_m) else 0.0)
            _ax.plot(_means, bin_centres, label=_label)
        _ax.set_title(title)
        _ax.set_xlabel('Std Dev (m)')
        _ax.grid(True, alpha=0.3)
    axs[0].set_ylabel('Height Above Ground (m)')
    axs[2].legend()
    plt.tight_layout()
    plt.rcParams['figure.dpi'] = 300
    plt.savefig(r"C:\\Users\\gglynn\\OneDrive - University of Tasmania\Desktop\fuzziness.png", dpi=300, bbox_inches='tight')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 7 — Plot: 3D fuzziness vs height

    Combined XYZ std dev — overall spatial spread of returns within each voxel.
    """)
    return


@app.cell
def _(bin_centres, bins, np, plt, results):
    plt.figure(figsize=(6, 10))
    for _label, _data in results.items():
        _means = []
        for _i in range(len(bins) - 1):
            _m = (_data['heights'] >= bins[_i]) & (_data['heights'] < bins[_i + 1])
            _means.append(float(np.mean(_data['xyz_std'][_m])) if np.any(_m) else 0.0)
        plt.plot(_means, bin_centres, label=_label, linewidth=2)
    plt.xlabel('3D Std Dev (m)')
    plt.ylabel('Height Above Ground (m)')
    plt.title('Voxel Fuzziness (std dev X,Y,Z) vs Height')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 8 — Plot: Slice histograms at selected heights

    Distribution of points-per-voxel at specific canopy heights.
    """)
    return


@app.cell
def _(np, plt, results):
    SELECTED_HEIGHTS = [1.3, 2.0, 5.0, 10.0]  # metres HAG
    BAND_HALF_WIDTH = 0.25  # ± m around each height
    for h in SELECTED_HEIGHTS:
        plt.figure(figsize=(6, 4))
        for _label, _data in results.items():
            _m = (_data['heights'] >= h - BAND_HALF_WIDTH) & (_data['heights'] < h + BAND_HALF_WIDTH)
            if np.any(_m):
                plt.hist(_data['counts'][_m], bins=20, alpha=0.4, label=_label)
        plt.title(f'Points per Voxel at ~{h} m HAG')
        plt.xlabel('Points per Voxel')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell 9 — Density rasters by 2 m height bin

    For each scan and each 2 m height bin:
    - Count points per 1 m² XY cell
    - Save as GeoTIFF
    - Plot all bins side by side

    Reads files fresh — does not depend on voxel stats above.
    """)
    return


@app.cell
def _(
    CRS,
    FILES,
    OUTPUT_DIR,
    Path,
    RASTER_RES,
    from_origin,
    json,
    np,
    pdal,
    plt,
    rasterio,
):
    HEIGHT_BINS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14)]

    def compute_density_rasters(filepath, height_bins, res=RASTER_RES):
        pipeline = pdal.Pipeline(json.dumps({'pipeline': [{'type': 'readers.las', 'filename': str(_filepath)}]}))
        pipeline.execute()
        arr = pipeline.arrays[0]
        x = arr['X']
        y = arr['Y']
        hag = arr['HeightAboveGround']
        x_min = np.floor(x.min() / res) * res
        x_max = np.ceil(x.max() / res) * res
        y_max = np.ceil(y.max() / res) * res
        n_cols = int((x_max - x_min) / res)
        n_rows = int((y_max - np.floor(y.min() / res) * res) / res)
        transform = from_origin(x_min, y_max, res, res)
        col_idx = np.floor((x - x_min) / res).astype(np.int32)
        row_idx = np.floor((y_max - y) / res).astype(np.int32)
        valid = (col_idx >= 0) & (col_idx < n_cols) & (row_idx >= 0) & (row_idx < n_rows)
        col_idx = col_idx[valid]
        row_idx = row_idx[valid]
        hag_v = hag[valid]
        rasters = {}
        for hmin, hmax in height_bins:
            mask = (hag_v >= hmin) & (hag_v < hmax)
            grid = np.zeros((n_rows, n_cols), dtype=np.float32)
            np.add.at(grid, (row_idx[mask], col_idx[mask]), 1)
            rasters[hmin, hmax] = grid
        return (rasters, transform)

    def save_geotiff(grid, transform, filepath, crs):
        with rasterio.open(_filepath, 'w', driver='GTiff', height=grid.shape[0], width=grid.shape[1], count=1, dtype=grid.dtype, crs=crs, transform=transform, nodata=0) as dst:
            dst.write(grid, 1)
    all_rasters = {}
    for _label, _filepath in FILES.items():
        print(f'Computing rasters: {_label}')
        rasters, transform = compute_density_rasters(_filepath, HEIGHT_BINS)
        all_rasters[_label] = rasters
        for (hmin, hmax), grid in rasters.items():
            out = Path(OUTPUT_DIR) / f'{_label}_{hmin}to{hmax}m.tif'
            save_geotiff(grid, transform, str(out), CRS)
            occupied = grid[grid > 0]
            print(f'  {hmin}–{hmax} m  max={grid.max():.0f}  mean={occupied.mean():.1f} pts/m²  → {out.name}')
    n_labels = len(FILES)
    n_bins = len(HEIGHT_BINS)
    _fig, axes = plt.subplots(n_labels, n_bins, figsize=(n_bins * 3.5, n_labels * 4))
    if n_labels == 1:
        axes = axes[np.newaxis, :]
    for row, (_label, rasters) in enumerate(all_rasters.items()):
        vmax = max((g.max() for g in rasters.values()))
        for col, (hmin, hmax) in enumerate(HEIGHT_BINS):
            _ax = axes[row, col]
    # --- run ---
            grid = rasters[hmin, hmax]
            masked = np.ma.masked_where(grid == 0, grid)
            im = _ax.imshow(masked, cmap='viridis', vmin=0, vmax=vmax, interpolation='nearest')
            _ax.set_title(f'{hmin}–{hmax} m', fontsize=9)
            _ax.axis('off')
            if col == 0:
                _ax.set_ylabel(_label, fontsize=10)
                _ax.axis('on')
                _ax.set_xticks([])
                _ax.set_yticks([])
        cbar_ax = _fig.add_axes([0.92, 0.15 + row * 0.45, 0.015, 0.35])
        _fig.colorbar(im, cax=cbar_ax).set_label('pts/m²', fontsize=9)
    # --- plot ---
    _fig.suptitle('Point Density by 2 m Height Bin', fontsize=13)
    _fig.subplots_adjust(right=0.9, hspace=0.3, wspace=0.05)
    png_path = Path(OUTPUT_DIR) / 'density_rasters_multiplot.png'
    _fig.savefig(str(png_path), dpi=150, bbox_inches='tight')
    print(f'\nPlot saved → {png_path}')
    plt.show()
    return


if __name__ == "__main__":
    app.run()
