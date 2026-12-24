// One-sided contact planes and friction adapted from zhojyu/nedo (Apache-2.0).
struct Box { lo: vec4f, hi: vec4f, links: vec4u }
struct Pose { before: vec3f, after: vec3f }
struct Plane { point: vec3f, normal: vec3f, motion: vec3f }
@group(0) @binding(BIND_TREE) var<storage,read> tree: array<Box>;
@group(0) @binding(BIND_FACES) var<storage,read> triangles: array<vec4u>;
@group(0) @binding(BIND_POSE) var<storage,read> poses: array<Pose>;
@group(0) @binding(BIND_PLANES) var<storage,read_write> planes: array<Plane>;

fn query_body(p: vec3f) -> Plane {
    var best = 1e38;
    var best_gap = -1e38;
    var plane = Plane(vec3f(0), vec3f(0), vec3f(0));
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
    return plane;
}

@compute @workgroup_size(64)
fn body_query(@builtin(global_invocation_id) id:vec3u) {
    if (id.x >= N) { return; }
    planes[id.x] = query_body(nodes[id.x].x);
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

struct Sample { ids: vec4u, weights: vec4f }
@group(0) @binding(BIND_SAMPLES) var<storage,read> samples: array<Sample>;
@group(0) @binding(BIND_SFORCE) var<storage,read_write> sample_force: array<vec4f>;
@group(0) @binding(BIND_ROWS) var<storage,read> sample_rows: array<u32>;
@group(0) @binding(BIND_COLS) var<storage,read> sample_cols: array<u32>;
const SAMPLE_DAMPING: f32 = 0.5;
// Samples are soft penalty points, so they need a stiffer spring than vertices
// to hold the middle of a coarse triangle off a convex edge.
const SAMPLE_STIFFNESS: f32 = 64.0;
@group(0) @binding(BIND_SNORM) var<storage,read> sample_norm: array<f32>;

@compute @workgroup_size(64)
fn body_samples(@builtin(global_invocation_id) id: vec3u) {
    let s = id.x;
    if (s >= arrayLength(&samples)) { return; }
    let sample = samples[s];
    let margin = SAMPLE_MARGIN;
    var near = false;
    for (var k = 0u; k < 3u; k++) {
        if (sample.weights[k] <= 0.0) { continue; }
        let idx = sample.ids[k];
        if (idx >= N) { continue; }
        let pl = planes[idx];
        let l2 = dot(pl.normal, pl.normal);
        if (l2 == 0.0) { near = true; break; }
        let gap = dot(nodes[idx].x - pl.point, pl.normal) * inverseSqrt(l2);
        if (gap < margin) { near = true; break; }
    }
    var force = vec3f(0);
    if (near) {
        let p = sample.weights.x * nodes[sample.ids.x].x
              + sample.weights.y * nodes[sample.ids.y].x
              + sample.weights.z * nodes[sample.ids.z].x;
        let plane = query_body(p);
        let len = dot(plane.normal, plane.normal);
        if (len != 0.0) {
            let depth = SAMPLE_RADIUS - dot(p - plane.point, plane.normal);
            if (depth > 0.0) {
                let load = SAMPLE_STIFFNESS * BODY_STIFFNESS * depth * depth / BODY_RADIUS;
                let p0 = sample.weights.x * nodes[sample.ids.x].start
                       + sample.weights.y * nodes[sample.ids.y].start
                       + sample.weights.z * nodes[sample.ids.z].start;
                let relative = p - p0 - plane.motion;
                let slip = relative - dot(relative, plane.normal) * plane.normal;
                let ratio = min(length(slip) / (FRICTION_EPS * DT), 1.0);
                force = load * (FRICTION * ratio * (2.0 - ratio) * slip / max(length(slip), 1e-20) - plane.normal);
                // Viscous normal damping: surface samples are soft penalty points, so
                // without it a fast drop bounces elastically off edges and corners.
                let i0 = sample.ids.x; let i1 = sample.ids.y; let i2 = sample.ids.z;
                let invm = sample.weights.x * sample.weights.x / nodes[i0].mass
                         + sample.weights.y * sample.weights.y / nodes[i1].mass
                         + sample.weights.z * sample.weights.z / nodes[i2].mass;
                let k_eff = 2.0 * SAMPLE_STIFFNESS * BODY_STIFFNESS * depth / BODY_RADIUS;
                let damping = 2.0 * SAMPLE_DAMPING * sqrt(max(k_eff / max(invm, 1e-12), 0.0));
                let vn = dot(relative, plane.normal) / DT;
                force -= plane.normal * (damping * vn);
            }
        }
    }
    sample_force[s] = vec4f(force, 0.0);
}

@compute @workgroup_size(64)
fn body_sample_apply(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= N) { return; }
    var g = vec3f(0);
    for (var j = sample_rows[id.x]; j < sample_rows[id.x + 1u]; j++) {
        let entry = sample_cols[j];
        let s = entry / 3u;
        let k = entry % 3u;
        g += samples[s].weights[k] * sample_force[s].xyz;
    }
    nodes[id.x].g += g * sample_norm[id.x];
}

// Hard projection of sampled surface points onto the body: soft penalty alone
// lets fast motion and tangent chords dip below the surface between iterations.
// Each sample's correction is averaged back onto its triangle's vertices.
@compute @workgroup_size(64)
fn body_sample_corr(@builtin(global_invocation_id) id: vec3u) {
    let s = id.x;
    if (s >= arrayLength(&samples)) { return; }
    let sample = samples[s];
    // A triangle entirely farther than its longest edge from the body cannot
    // touch it: every point of the triangle is within that edge of a vertex.
    var near = false;
    for (var k = 0u; k < 3u; k++) {
        if (sample.weights[k] <= 0.0) { continue; }
        let idx = sample.ids[k];
        if (idx >= N) { continue; }
        let pl = planes[idx];
        let l2 = dot(pl.normal, pl.normal);
        if (l2 == 0.0) { near = true; break; }
        let gap = dot(nodes[idx].x - pl.point, pl.normal) * inverseSqrt(l2);
        if (gap < SAMPLE_MARGIN) { near = true; break; }
    }
    if (!near) { sample_force[s] = vec4f(0); return; }
    let p = sample.weights.x * nodes[sample.ids.x].x
          + sample.weights.y * nodes[sample.ids.y].x
          + sample.weights.z * nodes[sample.ids.z].x;
    let plane = query_body(p);
    let len = dot(plane.normal, plane.normal);
    var correction = vec4f(0);
    if (len != 0.0) {
        let depth = SAMPLE_RADIUS - dot(p - plane.point, plane.normal);
        if (depth > 0.0) {
            var delta = depth / len * plane.normal;
            let l = length(delta);
            if (l > 0.05) { delta *= 0.05 / l; }
            // Store the constraint correction delta and 1/|w|^2 so the project
            // pass can weight overlapping samples by their barycentric support.
            let w = sample.weights;
            let z = max(dot(w.xyz, w.xyz), 1e-12);
            correction = vec4f(delta / z, 1.0 / z);
        }
    }
    sample_force[s] = correction;
}

const SAMPLE_PROJECT_RELAX: f32 = 0.8;
@compute @workgroup_size(64)
fn body_sample_project(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= N || nodes[id.x].pinned != 0.0) { return; }
    // Average the inverse-mass corrections of active samples only: inactive
    // neighbours must not dilute a localized penetration, and a uniform active
    // field must translate each vertex exactly by its correction.
    var num = vec3f(0);
    var den = 0.0;
    for (var j = sample_rows[id.x]; j < sample_rows[id.x + 1u]; j++) {
        let entry = sample_cols[j];
        let s = entry / 3u;
        let k = entry % 3u;
        let f = sample_force[s];
        let w2 = samples[s].weights[k] * samples[s].weights[k];
        num += w2 * f.xyz;
        den += w2 * f.w;
    }
    if (den > 0.0) {
        nodes[id.x].x += SAMPLE_PROJECT_RELAX * num / den;
    }
}
