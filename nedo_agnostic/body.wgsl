// One-sided contact planes and friction adapted from zhojyu/nedo (Apache-2.0).
struct Box { lo: vec4f, hi: vec4f, links: vec4u }
struct Pose { before: vec3f, after: vec3f }
struct Plane { point: vec3f, normal: vec3f, motion: vec3f }
@group(0) @binding(BIND_TREE) var<storage,read> tree: array<Box>;
@group(0) @binding(BIND_FACES) var<storage,read> triangles: array<vec4u>;
@group(0) @binding(BIND_POSE) var<storage,read> poses: array<Pose>;
@group(0) @binding(BIND_PLANES) var<storage,read_write> planes: array<Plane>;

@compute @workgroup_size(64)
fn body_query(@builtin(global_invocation_id) id:vec3u) {
    if (id.x >= N) { return; }
    let p = nodes[id.x].start;
    var best = 1e38;
    var best_gap = -1e38;
    var plane: Plane;
    var i = 0u;
    while (i < arrayLength(&tree)) {
        let box = tree[i];
        let delta = p - clamp(p,box.lo.xyz,box.hi.xyz);
        if (dot(delta,delta) > best) { i = box.links.x; continue; }
        i++;
        for (var j = box.links.y; j < box.links.y+box.links.z; j++) {
            let ids = triangles[j];
            let u = poses[ids.x]; let v = poses[ids.y]; let w = poses[ids.z];
            let n = cross(v.before-u.before,w.before-u.before);
            let area = dot(n,n);
            if (area < 1e-20) { continue; }
            let face = n * inverseSqrt(area);
            let bary = -triangle_weights(p,u.before,v.before,w.before).yzw;
            let old = bary.x*u.before + bary.y*v.before + bary.z*w.before;
            let offset = p-old;
            let d2 = dot(offset,offset);
            let gap = dot(offset,face);
            // Distances to faces sharing a closest edge can tie in FP32. Prefer
            // the face the point is in front of, not one whose plane it is behind.
            let tol = 1e-6 * max(min(best,1e30),1.0);
            if (d2 > best + tol || (abs(d2-best) <= tol && gap <= best_gap)) { continue; }
            best = min(best,d2);
            best_gap = gap;
            var normal = face;
            if (d2 > 1e-14 && gap >= 0.0) { normal = normalize(offset); }
            let point = bary.x*u.after + bary.y*v.after + bary.z*w.after;
            plane = Plane(point,normal,point-old);
        }
    }
    planes[id.x] = plane;
}

@compute @workgroup_size(64)
fn body_project(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= N) { return; }
    let node = nodes[id.x];
    if (node.pinned != 0.0) { return; }
    let plane = planes[id.x];
    let len = dot(plane.normal,plane.normal);
    if (len == 0.0) { return; }
    let gap = dot(node.x-plane.point,plane.normal);
    if (gap < 0.0) {
        nodes[id.x].x = node.x - gap/len*plane.normal;
    }
}

@compute @workgroup_size(64)
fn body_gradient(@builtin(global_invocation_id) id:vec3u) {
    if (id.x >= N) { return; }
    let plane = planes[id.x];
    let node = nodes[id.x];
    let depth = BODY_RADIUS-dot(node.x-plane.point,plane.normal);
    if (depth <= 0.0 || dot(plane.normal,plane.normal) == 0.0) { return; }
    let load = BODY_STIFFNESS*depth*depth/BODY_RADIUS;
    let relative = node.x-node.start-plane.motion;
    let slip = relative-dot(relative,plane.normal)*plane.normal;
    let ratio = min(length(slip)/(FRICTION_EPS*DT),1.0);
    nodes[id.x].g += load*(FRICTION*ratio*(2.0-ratio)*slip/max(length(slip),1e-20)-plane.normal);
}
