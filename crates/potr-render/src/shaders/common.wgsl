// Copyright 2024-2026 Arthur Brussee and the Brush contributors (structure of the
// render pipeline), 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// Shared helpers. Large 1D dispatches are split over (x, y) workgroup grids because
// a single dimension is limited to 65535 workgroups.

fn linear_workgroup(wid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return wid.x + wid.y * nwg.x;
}
