# Hi3D Modly extension notes

## Project map

- `manifest.json` declares the extension identity, model node, workflow inputs, and parameters.
- `generator.py` implements the `Hi3DRefinerGenerator` Modly adapter and image-view helper.
- `setup.py` creates the extension-local `venv` and installs runtime dependencies. Model weights are expected to be managed by Modly from the Hugging Face metadata in the manifest.

## Modly references

- Extension overview: https://modly3d.app/extensions
- Developer documentation: https://modly3d.app/docs
- Read the Build an Extension, manifest.json, generator.py, and Test & Publish pages before changing the extension contract.
- Compare a current, working extension in the official catalog when Modly behavior is unclear. The app runtime is the final authority; catalog examples can document version-specific workarounds.

## Compatibility gotchas

- Keep the manifest's `generator_class` equal to the class name in `generator.py`.
- Keep node input order and labels aligned: Hi3D expects the front reference image and coarse mesh.
- Modly's generation call may omit `node_id` from its arguments. Current runners expose the selected model node through `MODEL_NODE_ID` on the generator/environment; preserve that route and the extractor-parameter fallback when dispatching utility nodes.
- The front-view node is preprocessing only and must report itself downloaded without checking the Hi3D model weights. Keep download/readiness checks scoped to the `refine-mesh` node.
- Generation returns an output file path. The front-view helper writes a PNG into the extension output directory and returns its path for downstream image nodes; do not return raw bytes from `generate`.
- `setup.py` installs CUDA-specific dependencies. Check the user's CUDA/PyTorch compatibility and the Hi3D upstream install instructions before changing versions; avoid installing weights in setup because Modly manages downloads separately.
- The Flash Attention shim is a compatibility fallback, not the upstream CUDA kernel. It favors availability over speed and may use substantial memory.
- Large grid resolutions need substantial GPU memory. Preserve explicit cancellation checks and progress callbacks in long inference paths.
- Keep preprocessing helpers independent of model loading where possible so they remain usable without downloading Hi3D weights.

## Working safely

- Avoid changing the working mesh refinement path while editing preprocessing.
- Before release, test the extension in the target Modly build with: a model download, a real mesh + front image, each supported sheet layout, and a workflow that connects the extractor to the refiner.
- Do not assume a manifest parameter is passed unchanged: inspect the target Modly runtime's actual generator call when a node behaves unexpectedly.
