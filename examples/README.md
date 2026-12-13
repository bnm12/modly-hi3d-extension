# Example workflows

## Multiview to high-res

`multiview-to-high-res.json` shows a multi-view image flowing through front-view extraction, Hunyuan3D multi-view generation, Hi3D mesh refinement at 1536 resolution, print-ready mesh processing, optimization, and STL export.

Import the JSON from Modly's workflow UI. Before running it, install the extensions referenced by the workflow: `hunyuan3d-mv`, this Hi3D extension, `pymeshlab`, `mesh-optimizer`, and `mesh-exporter`. Select the multiview input image in the image node. The exporter uses its default output location so the workflow does not depend on the creator's machine paths.
