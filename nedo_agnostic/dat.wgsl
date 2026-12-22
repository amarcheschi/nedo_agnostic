// Division-plane truncation adapted from zhojyu/nedo@7fdfb8c collision/{dat,separators}.py (Apache-2.0).
const SWEPT = true;
const MAX_STEP = GAMMA * QUERY_RADIUS * 0.5;

// Keep the unprojected inertial target for the energy, and the previous learned
// displacement for the network. Only direction is scratch between proposals.
@compute @workgroup_size(64)
fn dat_predict(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i >= N) { return; }
    nodes[i].direction = nodes[i].x - nodes[i].start;
    nodes[i].x = nodes[i].start;
}

@compute @workgroup_size(64)
fn dat_propose(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i >= N) { return; }
    let dx = exp(history[part(i)].log_scale)*nodes[i].direction;
    nodes[i].direction = select(dx,vec3f(0),nodes[i].pinned != 0.0);
    nodes[i].prev_g = nodes[i].g;
}

@compute @workgroup_size(64)
fn dat_refit(@builtin(global_invocation_id) id:vec3u) {
    // Scratch previously holding contact forces is dead until the next refit.
    if (id.x < N) { atomicStore(&accum[id.x], bitcast<u32>(1.0)); }
    refit_tile(id.x);
}

fn clip_motion(i:u32, clearance:f32, approach:f32) {
    if (approach > max(clearance,0.0)) {
        let t = GAMMA*max(clearance,0.0)/approach;
        // Nonnegative float bits have the same ordering as unsigned integers.
        atomicMin(&accum[i],bitcast<u32>(t));
    }
}

// The positive primitive is x (VT) or x,y (EE); the other vertices are negative.
// Work relative to z to keep support distances accurate far from the origin.
fn certify(axis:vec3f, x:vec3f, y:vec3f, t:vec3f, ee:bool) -> vec4f {
    let len = length(axis);
    if (len <= 1e-12) { return vec4f(0); }
    let n = axis/len;
    let px = dot(x,n); let py = dot(y,n); let pt = dot(t,n);
    let pos = select(px,min(px,py),ee);
    let neg = max(max(0.0,pt),select(py,0.0,ee));
    let reverse_pos = select(px,max(px,py),ee);
    let reverse_neg = min(min(0.0,pt),select(py,0.0,ee));
    if (reverse_neg > reverse_pos) { return vec4f(-n,reverse_neg-reverse_pos); }
    return vec4f(n,pos-neg);
}

fn process_pair(ids:vec4u, coeff:vec4f, ee:bool) {
    let u = nodes[ids.x]; let v = nodes[ids.y];
    let r = nodes[ids.z]; let s = nodes[ids.w];
    let x = u.x-r.x; let y = v.x-r.x; let t = s.x-r.x;
    let scale = max(max(abs(u.x),abs(v.x)),max(abs(r.x),abs(s.x)));
    let eps = max(1e-6,4.7683716e-7*max(scale.x,max(scale.y,scale.z)));
    let axis = coeff.x*x + coeff.y*y + coeff.w*t;
    var sep = certify(axis,x,y,t,ee);
    if (sep.w < 2.0*eps) {
        let normal = cross(select(y,y-x,ee),t);
        let alt = certify(normal,x,y,t,ee);
        if (alt.w > sep.w) { sep = alt; }
    }
    if (sep.w <= 0.0) { return; }
    let n = sep.xyz;
    let dx = dot(u.direction,n); let dy = dot(v.direction,n);
    let dz = dot(r.direction,n); let dt = dot(s.direction,n);
    let pos = max(max(0.0,-dx),select(0.0,-dy,ee));
    let neg = max(max(0.0,max(dz,dt)),select(dy,0.0,ee));
    if (pos+neg <= 0.0) { return; }
    let lo = clamp(eps/sep.w,0.05,0.5);
    let ratio = clamp(neg/(pos+neg),lo,1.0-lo);
    let support = max(max(0.0,dot(t,n)),select(dot(y,n),0.0,ee));
    let plane = support+ratio*sep.w;
    clip_motion(ids.x,dot(x,n)-plane-eps,-dx);
    if (ee) { clip_motion(ids.y,dot(y,n)-plane-eps,-dy); }
    else { clip_motion(ids.y,plane-dot(y,n)-eps,dy); }
    clip_motion(ids.z,plane-eps,dz);
    clip_motion(ids.w,plane-dot(t,n)-eps,dt);
}

@compute @workgroup_size(64)
fn dat_pairs(@builtin(global_invocation_id) id:vec3u) { query_pairs(id); }

fn accept_motion(i:u32) -> vec3f {
    let delta = nodes[i].direction;
    let fraction_limit = bitcast<f32>(atomicLoad(&accum[i]));
    let before = nodes[i].x;
    nodes[i].x = before + min(fraction_limit,MAX_STEP/max(length(delta),1e-20))*delta;
    return nodes[i].x-before;
}

@compute @workgroup_size(64)
fn dat_accept_prediction(@builtin(global_invocation_id) id:vec3u) {
    if (id.x < N) { _ = accept_motion(id.x); }
}

@compute @workgroup_size(64)
fn dat_accept_update(@builtin(global_invocation_id) id:vec3u) {
    if (id.x < arrayLength(&history)) { history[id.x].log_scale = min(history[id.x].log_scale,vec3f(log(MAX_STEP))); }
    if (id.x < N) { nodes[id.x].prev_dx = accept_motion(id.x); }
}
