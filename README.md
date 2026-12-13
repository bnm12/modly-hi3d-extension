# Modly Hi3D Mesh Refiner

A Modly extension that refines an existing coarse mesh using a front reference image and Hi3D v1.0. It also provides a workflow helper for selecting a front view from a multi-view image sheet.

## Install in Modly

Install from GitHub using this repository URL, then let Modly set up the extension and download the model weights:

`https://github.com/DrHepa/modly-hi3d-extension`

The extension targets an NVIDIA GPU and uses the CUDA-enabled PyTorch stack configured in `setup.py`. Requirements and supported resolution choices are declared in `manifest.json`.

## Files

- `manifest.json` declares the model and workflow nodes.
- `generator.py` implements mesh refinement and front-view extraction.
- `setup.py` creates the extension-local Python environment and installs inference dependencies.
- `AGENTS.md` records Modly documentation references and maintenance gotchas.

Model weights and generated output files are not tracked in this repository.
