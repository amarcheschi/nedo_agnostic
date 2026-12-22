// Animated rest frames and regularizers from zhojyu/nedo@7fdfb8c (Apache-2.0).
struct TargetPose { before: vec3f, after: vec3f }
@group(0) @binding(BIND_POSE) var<storage,read> targets: array<TargetPose>;

@compute @workgroup_size(64)
fn body_rest(@builtin(global_invocation_id) id:vec3u) {
    if (id.x>=BODY_FACES) { return; }
    let i = FIRST_FACE+id.x;
    let ids = elements[i].ids.xyz-vec3u(NC);
    let origin = targets[ids.x].after;
    let u = targets[ids.y].after-origin;
    let v = targets[ids.z].after-origin;
    let len = max(length(u),1e-8);
    let axis = u/len;
    let normal = cross(u,v);
    let area2 = max(length(normal),1e-12);
    let h = max(dot(v,cross(normal/area2,axis)),1e-8);
    elements[i].dm = mat3x3f(vec3f(1.0/len,0,0),vec3f(-dot(v,axis)/(len*h),1.0/h,0),vec3f(0));
    elements[i].material.x = 0.5*area2;
}

@compute @workgroup_size(64)
fn joint_predict(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i>=N) { return; }
    // After predict, prev_v is scratch until finish restores velocity history.
    if (i>=NC) {
        let p = targets[i-NC];
        nodes[i].start = nodes[i].x;
        nodes[i].prev_v = nodes[i].x+(p.after-p.before);
    } else {
        nodes[i].prev_v = nodes[i].x;
        nodes[i].x = nodes[i].start;
    }
}

@compute @workgroup_size(64)
fn joint_remaining(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i<N) { nodes[i].direction = nodes[i].prev_v-nodes[i].x; }
}

@compute @workgroup_size(64)
fn body_spring(@builtin(global_invocation_id) id:vec3u) {
    let i = NC+id.x;
    if (i>=N) { return; }
    let d = nodes[i].x-targets[id.x].after;
    var force = TARGET_K*d;
    if (LAP_K>0.0) {
        for (var j=graph[i];j<graph[i+1u];j++) {
            let k = graph[j];
            force += LAP_K*(d-(nodes[k].x-targets[k-NC].after));
        }
    }
    nodes[i].g += force;
}
