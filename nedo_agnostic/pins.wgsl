// Prescribed constraints are applied before predict captures the start pose.
struct Pin { target_position: vec3f, index: u32 }
@group(0) @binding(BIND_PINS) var<storage,read> pins: array<Pin>;

@compute @workgroup_size(64)
fn prescribe(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&pins)) { return; }
    let pin = pins[id.x];
    nodes[pin.index].x = pin.target_position;
}
