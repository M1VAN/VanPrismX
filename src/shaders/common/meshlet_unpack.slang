// VanPrismX - Shared 32-lane warp-shuffle triangle micro-index unpacker for Mesh Shaders
module meshlet_unpack;

// Unpacks one triangle (3 x uint8 micro-indices) per lane for a 32-triangle batch using wave shuffles.
// Must be called in warp-uniform control flow (all 32 lanes active).
public uint3 UnpackMeshletTriangleWarp(
    uint* triWords,
    uint triangleOffset,
    uint triangleCount,
    uint batchTriStart,
    uint threadID
) {
    uint batchByteOffset = triangleOffset + (batchTriStart * 3u);
    uint baseWordIdx = batchByteOffset >> 2u;
    uint baseByteRem = batchByteOffset & 3u;

    uint remainingTris = min(32u, triangleCount - batchTriStart);
    uint validWords = (baseByteRem + (remainingTris * 3u) + 3u) >> 2u;

    uint loadedWord = (threadID < validWords) ? triWords[baseWordIdx + threadID] : 0u;

    uint localByte = baseByteRem + (threadID * 3u);
    uint wordLane  = localByte >> 2u;
    uint byteShift = (localByte & 3u) << 3u;

    uint wLo = WaveReadLaneAt(loadedWord, wordLane);
    uint wHi = WaveReadLaneAt(loadedWord, wordLane + 1u);
    uint packedTri = (byteShift == 0u) ? wLo : ((wLo >> byteShift) | (wHi << (32u - byteShift)));

    return uint3(
        packedTri & 0xFFu,
        (packedTri >> 8u) & 0xFFu,
        (packedTri >> 16u) & 0xFFu
    );
}
