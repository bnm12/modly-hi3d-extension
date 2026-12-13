# Hi3D Mesh Refiner for Modly

Modly extension for refining an existing coarse mesh with Hi3D v1.0, using a front-view reference image. It also includes an image-only block that extracts one view from a multi-view sheet.

**Repository:** <https://github.com/bnm12/modly-hi3d-extension>

## Workflow example

The included [Multiview to high-res workflow](examples/multiview-to-high-res.json) sends a four-view image to a multi-view mesh generator and, in parallel, extracts the front view. Hi3D refines the generated mesh using that front image. The example then runs print preparation, mesh optimization, and STL export.

![Modly workflow with a four-view input and the correctly extracted front view](examples/assets/workflow-overview.png)

The image below shows the source sheet and its corresponding single front view:

| Four-view input | Front-view reference |
| --- | --- |
| ![Four-view character sheet](examples/assets/dwarf-multiview.jpg) | ![Matching single front view](examples/assets/dwarf-front-view.jpg) |

## Install

1. In Modly, open **Models** and choose **Install from GitHub**.
2. Enter this repository URL: <https://github.com/bnm12/modly-hi3d-extension>.
3. Let Modly prepare the extension environment.
4. Download the Hi3D model weights for **Refine Mesh (Hi3D)** from Modly's Models page.

The extractor is image preprocessing and does not need the Hi3D checkpoint. The mesh-refinement node does.

## Use the blocks

### Extract Front View

Connect a multi-view image and select its layout. For a four-view turnaround arranged left to right, use **Horizontal Strip**, **Strip Slices: 4**, and **View Slot: 1st**. The extractor writes a PNG into the extension output directory and passes that image to the next node.

`Auto-detect` uses the image aspect ratio as a heuristic. If it selects the wrong layout or number of views, set the layout and slice count explicitly. In particular, a four-view image may not be four times wider than it is tall, so an automatically detected strip count can be wrong.

### Refine Mesh (Hi3D)

Connect a front-view image to **Front** and an existing mesh to **Mesh**. Select a grid resolution supported by your GPU:

- **512³** for lower VRAM use
- **1024³** for high detail
- **1536³** for very high detail and high VRAM use

The manifest declares a 16 GB VRAM target. The supplied setup installs the Windows CUDA 12.4 PyTorch stack; see [`setup.py`](setup.py) before using a different platform or CUDA configuration.

The included workflow uses the **1536³** Hi3D setting with 25 inference steps and sequential CPU offload enabled. The workflow screenshot and STL preview images below are examples from successful local runs.

## From multi-view strip to refined STL

The multi-view generator uses the turnaround strip to create the initial, lower-resolution mesh. Hi3D then refines that mesh using the extracted front reference, producing the higher-resolution result. The STL previews are separate illustrative examples; the STL files themselves are not included.

| 1. Generate the initial mesh | 2. Refine with the front reference |
| --- | --- |
| ![Four-view input strip](examples/assets/dwarf-multiview.jpg) | ![Extracted front-view reference](examples/assets/dwarf-front-view.jpg) |
| **Hunyuan3D MV** creates the low-resolution mesh from the strip above. | **Hi3D** takes the front reference above together with the low-resolution mesh from the first stage. |
| ↓ Low-resolution STL preview | ↓ High-resolution STL preview |
| ![Low-resolution STL preview](examples/assets/stl-low-resolution-preview.png) | ![High-resolution STL preview](examples/assets/stl-high-resolution-preview.png) |

## Import the example workflow

Import [`examples/multiview-to-high-res.json`](examples/multiview-to-high-res.json) in Modly's workflow UI. The workflow expects these extensions to be installed in addition to this one:

- [Hunyuan3D 2 MV for Modly](https://github.com/open-southeners/modly-hunyuan3d-mv-extension) (`hunyuan3d-mv`)
- PyMeshLab (`pymeshlab`)
- Mesh Optimizer (`mesh-optimizer`)
- Mesh Exporter (`mesh-exporter`)

Select the input image in the workflow's **Image** node. The example sets the extractor to a four-slice horizontal strip and the first view. If your sheet uses a different layout or ordering, change those parameters before running it.

## Project files

- [`manifest.json`](manifest.json) declares the model-refinement and front-view workflow nodes.
- [`generator.py`](generator.py) implements the Hi3D adapter and image extraction.
- [`setup.py`](setup.py) prepares the extension-local Python environment and dependencies.
- [`AGENTS.md`](AGENTS.md) records Modly documentation links and maintenance gotchas for future contributors.
- [`examples/`](examples/) contains the importable workflow and its visual assets.
- [`LICENSE`](LICENSE) covers this extension's original integration code and documentation; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for upstream credits and separate terms.

## Credits and licenses

Hi3D v1.0 is developed by [hi3d-official](https://github.com/hi3d-official/Hi3Dv1.0). Its implementation and weights are covered by the [Hi3D Open License Agreement v1.0](https://github.com/hi3d-official/Hi3Dv1.0/blob/main/LICENSE), which is separate from this extension's MIT license. Commercial integrations must follow Hi3D's attribution requirements, including displaying **Powered by Hi3D 1.0** with a link to [hi3d.ai](https://hi3d.ai/). The example workflow also uses [Hunyuan3D 2 MV for Modly](https://github.com/open-southeners/modly-hunyuan3d-mv-extension); its code, weights, and license are separate. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.

For Modly's extension contract, see the [developer documentation](https://modly3d.app/docs), [publish checklist](https://modly3d.app/docs/publish), and [extension catalog](https://modly3d.app/extensions).

Model weights, local environments, and generated outputs are not stored in this repository.
