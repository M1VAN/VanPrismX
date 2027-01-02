#!/usr/bin/env python3
"""Verify Slang reflection JSON struct sizes & field offsets match C++ ABI."""

import json
import sys
from pathlib import Path
from typing import Any

EXPECTED_STRUCTS: dict[str, tuple[int, dict[str, int]]] = {
    "GpuFrameUniforms": (
        848,
        {
            "viewProj": 0,
            "invViewProj": 64,
            "modelMatrix": 128,
            "cameraPosAndExposure": 192,
            "sunDirAndIntensity": 208,
            "sunColorAndSkyFallback": 224,
            "shIrradiance": 240,
            "vertexPositionsAddr": 352,
            "vertexAttributesAddr": 360,
            "meshletsAddr": 368,
            "meshletVerticesAddr": 376,
            "meshletTrianglesAddr": 384,
            "meshletBoundsAddr": 392,
            "materialsAddr": 400,
            "cullingParamsAddr": 408,
            "cullingOutputAddr": 416,
            "dfgLutTexIdx": 424,
            "prefilteredEnvCubemapIdx": 428,
            "debugMode": 432,
            "toneMapMode": 436,
            "totalMeshlets": 440,
            "opaqueMeshletCount": 444,
            "maskMeshletCount": 448,
            "time": 452,
            "_pad0": 456,
            "_pad1": 460,
            "view": 464,
            "prevView": 528,
            "prevViewProj": 592,
            "projParams": 656,
            "prevProjParams": 672,
            "hizParams": 688,
            "visibleOpaqueIdsAddr": 704,
            "visibleMaskIdsAddr": 712,
            "phase2CandidatesAddr": 720,
            "hizFlags": 728,
            "_pad2": 732,
            "rtIndicesAddr": 736,
            "rtTriMaterialAddr": 744,
            "opaqueTriangleCount": 752,
            "rtFlags": 756,
            "sunAngularRadiusRad": 760,
            "frameIndex": 764,
            "emissiveTrianglesAddr": 768,
            "emissiveCdfAddr": 776,
            "hdriSatRectsAddr": 784,
            "hdriSplitTreeAddr": 792,
            "emissiveTriangleCount": 800,
            "restirReuseTexIdx": 804,
            "totalEmissiveFlux": 816,
            "hashGridMinCellSize": 820,
            "hashGridAccumAddr": 824,
            "hashGridResolvedAddr": 832,
            "_pad3": 840,
        },
    ),
    "GpuCullCounters": (
        32,
        {
            "phase1VisibleOpaque": 0,
            "phase1VisibleMask": 4,
            "phase2CandidateCount": 8,
            "phase2VisibleOpaque": 12,
            "phase2VisibleMask": 16,
            "_pad0": 20,
            "_pad1": 24,
            "_pad2": 28,
        },
    ),
    "GpuCullingOutputs": (
        64,
        {
            "visibleMeshlets": 0,
            "frustumCulled": 4,
            "coneCulled": 8,
            "phase1Occluded": 12,
            "phase1Visible": 16,
            "phase2Rescued": 20,
            "_pad": 24,
        },
    ),
    "MeshletPushConstants": (
        32,
        {
            "frameUniformsAddr": 0,
            "cullCountersAddr": 8,
            "counterSlot": 16,
            "isMaskPass": 20,
            "isPhase2": 24,
            "_pad": 28,
        },
    ),
    "GpuMaterial": (
        96,
        {
            "baseColorFactor": 0,
            "emissiveFactor": 16,
            "metallicFactor": 28,
            "roughnessFactor": 32,
            "normalScale": 36,
            "occlusionStrength": 40,
            "alphaCutoff": 44,
            "baseColorTexIdx": 48,
            "normalTexIdx": 52,
            "ormTexIdx": 56,
            "emissiveTexIdx": 60,
            "uvOffset": 64,
            "uvScale": 72,
            "uvRotation": 80,
            "samplerIdx": 84,
            "ior": 88,
            "flags": 92,
        },
    ),
    "Meshlet": (
        16,
        {
            "vertexOffset": 0,
            "triangleOffset": 4,
            "packedCountsAndMaterial": 8,
            "flags": 12,
        },
    ),
    "HdriSplitNode": (
        8,
        {
            "splitCoord": 0,
            "axis": 4,
        },
    ),
    "GpuEmissiveTriangle": (
        64,
        {
            "p0": 0,
            "area": 12,
            "p1": 16,
            "materialIdx": 28,
            "p2": 32,
            "flux": 44,
            "radiance": 48,
            "_pad": 60,
        },
    ),
    "GpuPresampledLight": (
        32,
        {
            "positionOrDir": 0,
            "invPdf": 12,
            "radiance": 16,
            "lightIndex": 28,
        },
    ),
    "GpuDiReservoir": (
        64,
        {
            "targetPosOrDir": 0,
            "lightIndex": 12,
            "radiance": 16,
            "weightSum": 28,
            "rgbVectorWeight": 32,
            "W": 44,
            "M": 48,
            "randomSeed": 52,
            "octLightNormal": 56,
            "targetPdf": 60,
        },
    ),
    "GpuHashGridAccumCell": (
        32,
        {
            "keyLo": 0,
            "keyHi": 4,
            "accumR": 8,
            "accumG": 12,
            "accumB": 16,
            "sampleCount": 20,
            "lastUsedFrame": 24,
            "_pad": 28,
        },
    ),
    "GpuHashGridResolvedCell": (
        32,
        {
            "keyLo": 0,
            "keyHi": 4,
            "radiance": 8,
            "sampleCount": 20,
            "lastUsedFrame": 24,
            "_pad": 28,
        },
    ),
}


def collect_structs(node: Any, out: dict[str, dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if node.get("kind") == "struct" and "name" in node and "fields" in node:
            name = node["name"]
            if name in EXPECTED_STRUCTS and name not in out:
                out[name] = node
        for value in node.values():
            collect_structs(value, out)
    elif isinstance(node, list):
        for item in node:
            collect_structs(item, out)


def extract_uniform_size(struct_node: dict[str, Any]) -> int | None:
    # Slang emits uniform size either on the field's binding parent or max(offset + size)
    # Walk fields to find the total struct byte size via layout info when present.
    binding = struct_node.get("binding")
    if isinstance(binding, dict) and binding.get("kind") == "uniform" and "size" in binding:
        return int(binding["size"])
    fields = struct_node.get("fields", [])
    max_end = 0
    for field in fields:
        fb = field.get("binding", {})
        if isinstance(fb, dict) and fb.get("kind") == "uniform":
            offset = int(fb.get("offset", 0))
            size = int(fb.get("size", 0))
            max_end = max(max_end, offset + size)
    return max_end if max_end > 0 else None


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <reflect.json>", file=sys.stderr)
        return 2

    json_path = Path(sys.argv[1])
    if not json_path.is_file():
        print(f"Reflection JSON not found: {json_path}", file=sys.stderr)
        return 1

    data = json.loads(json_path.read_text(encoding="utf-8"))
    found: dict[str, dict[str, Any]] = {}
    collect_structs(data, found)

    errors: list[str] = []
    verified = 0

    for struct_name, (expected_size, expected_offsets) in EXPECTED_STRUCTS.items():
        node = found.get(struct_name)
        if node is None:
            errors.append(f"{struct_name}: missing in Slang reflection")
            continue

        verified += 1
        field_offsets: dict[str, int] = {}
        for field in node.get("fields", []):
            fname = field.get("name")
            binding = field.get("binding", {})
            if fname and isinstance(binding, dict) and binding.get("kind") == "uniform":
                field_offsets[fname] = int(binding.get("offset", -1))

        for fname, exp_off in expected_offsets.items():
            if fname not in field_offsets:
                errors.append(f"{struct_name}.{fname}: missing in Slang reflection")
            elif field_offsets[fname] != exp_off:
                errors.append(
                    f"{struct_name}.{fname}: offset mismatch (Slang={field_offsets[fname]}, C++={exp_off})"
                )

        # Check exact end-of-struct byte size when Slang provides uniform size metadata
        actual_end = extract_uniform_size(node)
        if actual_end is not None and actual_end != expected_size:
            errors.append(
                f"{struct_name}: Slang size {actual_end} != C++ sizeof {expected_size}"
            )

    if verified == 0:
        print(f"No tracked ABI structs found in {json_path}", file=sys.stderr)
        return 1

    if errors:
        for err in errors:
            print(f"[ABI ERROR] {err}", file=sys.stderr)
        return 1

    print(f"Slang ABI parity verified for {verified} structs in {json_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
