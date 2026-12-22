// Discrete VT/EE penalties adapted from zhojyu/nedo@7fdfb8c, Apache-2.0.
const SWEPT = false;

@compute @workgroup_size(64)
fn refit(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < N) {
        for (var c = 0u; c < 3u; c++) { atomicStore(&accum[id.x*3u+c],0u); }
    }
    refit_tile(id.x);
}

// WGSL has integer atomics only. Accumulate FP32 without a fixed-point range limit.
fn add_force(i:u32, value:f32) {
    var old=atomicLoad(&accum[i]);
    loop {
        let result=atomicCompareExchangeWeak(&accum[i],old,bitcast<u32>(bitcast<f32>(old)+value));
        if (result.exchanged) { break; }
        old=result.old_value;
    }
}
fn add_vertex(i:u32, g:vec3f) {
    add_force(3u*i, g.x);
    add_force(3u*i+1u, g.y);
    add_force(3u*i+2u, g.z);
}
fn process_pair(ids:vec4u, coeff:vec4f, ee:bool) {
    let p = nodes[ids.x]; let q = nodes[ids.y];
    let r = nodes[ids.z]; let t = nodes[ids.w];
    let sep = coeff.y*(q.x-p.x) + coeff.z*(r.x-p.x) + coeff.w*(t.x-p.x);
    let relative = coeff.x*(p.x-p.start) + coeff.y*(q.x-q.start)
                 + coeff.z*(r.x-r.start) + coeff.w*(t.x-t.start);
    let dist=length(sep);
    let body = ids.x>=NC || ids.z>=NC;
    let radius = select(CLOTH_RADIUS,BODY_RADIUS,body);
    let stiffness = select(CLOTH_STIFFNESS,BODY_STIFFNESS,body);
    let friction = select(CLOTH_FRICTION,FRICTION,body);
    if (dist>=radius || dist<=1e-10) { return; }
    let normal=sep/dist;
    let depth=radius-dist;
    let load=stiffness*depth*depth/radius;
    let slip=relative-dot(relative,normal)*normal;
    let ratio=min(length(slip)/(FRICTION_EPS*DT),1.0);
    let g=load*(friction*ratio*(2.0-ratio)*slip/max(length(slip),1e-20)-normal);
    add_vertex(ids.x, coeff.x*g);
    add_vertex(ids.y, coeff.y*g);
    add_vertex(ids.z, coeff.z*g);
    add_vertex(ids.w, coeff.w*g);
}

@compute @workgroup_size(64)
fn contacts(@builtin(global_invocation_id) id:vec3u) { query_pairs(id); }

@compute @workgroup_size(64)
fn apply_contact(@builtin(global_invocation_id) id:vec3u) {
    if (id.x>=N) { return; }
    let i = 3u*id.x;
    let bits = vec3u(atomicLoad(&accum[i]), atomicLoad(&accum[i+1u]), atomicLoad(&accum[i+2u]));
    nodes[id.x].g += bitcast<vec3f>(bits);
}
