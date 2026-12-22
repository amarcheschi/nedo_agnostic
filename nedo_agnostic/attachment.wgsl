// Body-frame attachments from zhojyu/nedo@7fdfb8c scene.py and energy/stitch.py (Apache-2.0).
struct Anchor { ids: vec4u, bary: vec4f, offset: vec4f }
@group(0) @binding(BIND_ANCHORS) var<storage,read> anchors: array<Anchor>;
@group(0) @binding(BIND_ROWS) var<storage,read> rows: array<u32>;
@group(0) @binding(BIND_GOALS) var<storage,read_write> goals: array<vec4f>;

fn anchor_position(i:u32) -> vec3f { return ANCHOR_POSITION; }
fn unit(v: vec3f) -> vec3f { return v/max(length(v),1e-12); }

@compute @workgroup_size(64)
fn attachment_targets(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i >= N) { return; }
    // Sum by cloth vertex so several anchors can pull on it without atomics.
    var total = vec3f(0);
    for (var j = rows[i]; j < rows[i+1u]; j++) {
        let anchor = anchors[j];
        let u = anchor_position(anchor.ids.x);
        let v = anchor_position(anchor.ids.y);
        let r = anchor_position(anchor.ids.z);
        let tangent = unit(v-u);
        let normal = unit(cross(tangent,r-u));
        let local = mat3x3f(tangent,cross(normal,tangent),normal);
        total += anchor.bary.x*u + anchor.bary.y*v + anchor.bary.z*r + local*anchor.offset.xyz;
    }
    goals[i] = vec4f(total,f32(rows[i+1u]-rows[i]));
}

@compute @workgroup_size(64)
fn attachment_gradient(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i >= N) { return; }
    let goal = goals[i];
    nodes[i].g += ATTACHMENT_K*(goal.w*nodes[i].x-goal.xyz);
}
