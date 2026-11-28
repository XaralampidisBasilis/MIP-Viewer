# MIPViewer

MIPViewer is a browser-based research workbench for maximum intensity projection (MIP) of 3D NIfTI volumes. It opens a head-and-neck CT angiogram and lets you inspect both the projection and the work the GPU does to compute it.

[Open the GitHub Pages demo](https://xaralampidisbasilis.github.io/MIP-Viewer/) · [MIP fragment shader](src/shaders/mip_viewer/fragment.glsl) · [Reference papers](static/paper/references/)

![MIPViewer workbench showing the bundled head-and-neck CTA preview, intensity window, and grid and frame readouts](static/images/mip-workbench.webp)

## Explore the scan

1. Open the viewer in a desktop browser with hardware-accelerated WebGL2. It starts with the **10.8 MiB CTA preview**. Choose **Scan → High detail** to download the **83.8 MiB** scan and use the original demo’s higher-resolution render grid.
2. Drag to orbit, scroll or pinch to zoom, and right-drag or use two fingers to pan. **Reset view** returns to the opening angle and fits the scan to the viewport.
3. The viewer opens on **Display**. Adjust **Intensity floor** and **Intensity ceiling** together to set the contrast, or choose a different colormap. The window uses normalized intensities from 0 to 1.
4. Select **Open CT file** in the header or the **Scan** tab to load a single scalar 3D `.nii` or `.nii.gz` file. The browser processes it locally. Use **Load bundled CTA** to return to the demo.

| Tab | Controls |
| --- | --- |
| **Projection** | Cell or trace traversal, empty-space skipping toggle, distance or shadow-flag traversal, face extrema or discrete-path shadow maps, and 1–8 voxel blocks |
| **Display** | Intensity floor and ceiling, colormap, and reduced drawing resolution during camera motion |
| **Scan** | Open a local CT file, choose preview or high detail, and return to the bundled CTA |
| **Debug** | Master diagnostics toggle, winning-sample depth, position and gradients, texture fetch counts, and advanced shader diagnostics |

Use **Left Arrow** and **Right Arrow** to switch tabs from the keyboard. **Home** and **End** jump to the first and last tabs. With **Enable diagnostics** on, the viewport provides shortcuts for **MIP**, **MIP depth**, and **Fetches**. Turn it off to return to the standard projection and hide the shader views and advanced controls.

In **Projection**, choose a shadow-map method and block size, then select **Apply map settings**. Face extrema uses the face propagation from the [shadow-map method notes](shadow_distance_methods.tex). Discrete paths uses the existing vertex-path propagation. The running projection uses the previous map until a rebuild completes. With skipping off, the viewer saves the settings and waits to build the map until skipping is enabled.

The readouts show the source and render grids, render-grid spacing, and the current drawing-buffer size. The frame meter reports submitted frames per second during sustained interaction. Turn on **Measure FPS** to continue drawing and sampling at rest. With the toggle off, the viewer pauses drawing when idle.

## How the renderer computes MIP

1. **Prepare the volume.** The NIfTI loader reads scalar voxels, dimensions, and spacing. TensorFlow.js prepares the normalized volume and the packed block acceleration map. Three.js uploads them as 3D textures.
2. **Find the maximum.** For each pixel, the WebGL2 fragment shader intersects an orthographic ray with the volume bounds. In cell mode it reconstructs the trilinear interpolant along the ray segment as a cubic and evaluates the segment maximum. It keeps the largest intensity encountered along the ray. Block distance or shadow data can accelerate traversal.
3. **Color the result.** The display window maps the winning intensity into the chosen colormap. Diagnostic views visualize intermediate values such as the winning sample’s depth and the number of texture fetches.

![Texture-fetch diagnostic for the CTA preview with shader debug controls visible](static/images/mip-fetches.webp)

*The Fetches view colors pixels by the combined volume and acceleration-texture fetch count relative to the shader’s traversal limits.*

## Run locally

Use Node.js and a browser with hardware-accelerated WebGL2.

```sh
npm ci
npm run dev
```

Open the local address printed by Vite. Run `npm run build` to generate the static GitHub Pages build in `docs/`. To serve that production build locally, run `npx vite preview`. The build uses relative asset paths for the existing `/MIP-Viewer/` Pages address.

To regenerate the preview from the bundled scan, run `node scripts/generate-cta-preview.mjs`. The script samples at half the source dimensions while preserving the scan’s physical extent.

## Research and credits

MIPViewer is by Vasileios Xaralampidis. The [instructions for use](static/AI4HF-IFU-EN-MIPViewer.docx) describe its research and educational use. The repository includes [MIP rendering references](static/paper/references/) and [cardiac dataset source links](static/nifti/cardiac/source.txt).

The workbench design follows [ISOViewer](https://github.com/XaralampidisBasilis/ISO-Viewer). Its related isosurface research is documented in *High-Quality Analytic Isosurface Rendering for Web-Based Cardiac Imaging* (IEEE BIBE 2025). [Published paper](https://doi.org/10.1109/BIBE66822.2025.00019) · [Open-access manuscript](https://discovery.ucl.ac.uk/id/eprint/10227221/)

[MIT License](LICENSE.txt)
