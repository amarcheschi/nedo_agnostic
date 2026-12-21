// Discrete VT/EE penalties adapted from zhojyu/nedo@7fdfb8c, Apache-2.0.
struct Bounds { lo: vec3f, hi: vec3f }
@group(0) @binding(9) var<storage, read> prim: array<vec4u>;
@group(0) @binding(10) var<storage, read_write> boxes: array<Bounds>;
@group(0) @binding(11) var<storage, read_write> forces: array<atomic<u32>>;

fn bounds(ids: vec4u) -> Bounds {
    let x = nodes[ids.x].x; let y = nodes[ids.y].x; let z = nodes[ids.z].x;
    return Bounds(min(min(x,y),z), max(max(x,y),z));
}
fn overlap(q: Bounds, box: Bounds) -> bool {
    return all(q.hi + RADIUS >= box.lo) && all(q.lo - RADIUS <= box.hi);
}

// 32 spatially grouped primitives per box; refit to the current iterate.
@compute @workgroup_size(64)
fn refit(@builtin(global_invocation_id) id: vec3u) {
    let k = id.x;
    if (k < N) {
        for (var c = 0u; c < 3u; c++) { atomicStore(&forces[k*3u+c],0u); }
    }
    if (k >= arrayLength(&boxes)) { return; }
    let first = select(k*32u, NF+(k-FT)*32u, k>=FT);
    let end = min(first+32u,select(NF,NF+NE,k>=FT));
    var box = bounds(prim[first]);
    for (var i = first+1u; i < end; i++) {
        let bb = bounds(prim[i]);
        box.lo = min(box.lo,bb.lo); box.hi = max(box.hi,bb.hi);
    }
    boxes[k] = box;
}

fn near_vertex(i: u32, ids: vec3u) -> bool {
    for (var j = graph[i]; j < graph[i+1u]; j++) {
        if (any(ids == vec3u(graph[j]))) { return true; }
    }
    return false;
}
fn fraction(num: f32, den: f32) -> f32 { return clamp(num/max(den,1e-20),0.0,1.0); }
fn triangle_weights(p:vec3f, x:vec3f, y:vec3f, z:vec3f) -> vec4f {
    let u=y-x; let v=z-x; let n=cross(u,v); let area=dot(n,n);
    if (area > 1e-20) {
        let s=dot(cross(p-x,v),n)/area;
        let t=dot(cross(u,p-x),n)/area;
        if (min(min(s,t),1.0-s-t)>=0.0) { return vec4f(1,s+t-1.0,-s,-t); }
    }
    let xyz=array<vec3f,3>(x,y,z);
    var best=1e38;
    var bary=vec3f(0);
    for (var i=0u; i<3u; i++) {
        let j=(i+1u)%3u;
        let d=xyz[j]-xyz[i];
        let t=fraction(dot(p-xyz[i],d),dot(d,d));
        let delta=p-(xyz[i]+t*d);
        if (dot(delta,delta)<best) {
            best=dot(delta,delta);
            bary=vec3f(0); bary[i]=1.0-t; bary[j]=t;
        }
    }
    return vec4f(1,-bary);
}
fn edge_weights(x:vec3f, y:vec3f, z:vec3f, t:vec3f) -> vec4f {
    let u=y-x; let v=t-z; let r=x-z;
    let uu=dot(u,u); let vv=dot(v,v); let uv=dot(u,v);
    let axis=cross(u,v); let det=dot(axis,axis);
    var s=0.0;
    if (det>1e-8*uu*vv) { s=fraction(dot(cross(v,r),axis),det); }
    let h=fraction(uv*s+dot(v,r),vv);
    s=fraction(uv*h-dot(u,r),uu);
    return vec4f(1.0-s,s,h-1.0,-h);
}

// WGSL has integer atomics only. Accumulate FP32 without a fixed-point range limit.
fn add_force(i:u32, value:f32) {
    var old=atomicLoad(&forces[i]);
    loop {
        let result=atomicCompareExchangeWeak(&forces[i],old,bitcast<u32>(bitcast<f32>(old)+value));
        if (result.exchanged) { break; }
        old=result.old_value;
    }
}
fn scatter(ids:vec4u, coeff:vec4f) {
    var sep=vec3f(0); var relative=vec3f(0);
    for (var j=0u; j<4u; j++) {
        let p=nodes[ids[j]];
        sep+=coeff[j]*(p.x-nodes[ids.x].x);
        relative+=coeff[j]*(p.x-p.start);
    }
    let dist=length(sep);
    if (dist>=RADIUS || dist<=1e-10) { return; }
    let normal=sep/dist;
    let depth=RADIUS-dist;
    let load=1000.0*depth*depth/RADIUS;
    let slip=relative-dot(relative,normal)*normal;
    let ratio=min(length(slip)/(0.01*DT),1.0);
    let g=load*(0.6*ratio*(2.0-ratio)*slip/max(length(slip),1e-20)-normal);
    for (var j=0u; j<4u; j++) {
        for (var c=0u; c<3u; c++) { add_force(3u*ids[j]+c,coeff[j]*g[c]); }
    }
}

@compute @workgroup_size(64)
fn contacts(@builtin(global_invocation_id) id:vec3u) {
    if (id.x>=N+NE) { return; }
    let ee=id.x>=N;
    var query=vec4u(id.x);
    var first=0u; var end=FT; var base=0u; var limit=NF;
    if (ee) {
        query=prim[NF+id.x-N];
        first=FT+(id.x-N)/32u; end=arrayLength(&boxes); base=NF; limit=NF+NE;
    }
    let q=bounds(query);
    for (var k=first; k<end; k++) {
        if (!overlap(q,boxes[k])) { continue; }
        let offset=base+32u*select(k,k-FT,ee);
        for (var j=offset; j<min(offset+32u,limit); j++) {
            if (ee && j<=NF+id.x-N) { continue; }
            let rhs=prim[j];
            if (!overlap(q,bounds(rhs)) || near_vertex(query.x,rhs.xyz)) { continue; }
            let x=nodes[query.x].x; let y=nodes[rhs.x].x; let z=nodes[rhs.y].x;
            if (ee) {
                if (near_vertex(query.y,rhs.xyz)) { continue; }
                scatter(vec4u(query.xy,rhs.xy),edge_weights(x,nodes[query.y].x,y,z));
            } else {
                scatter(vec4u(query.x,rhs.xyz),triangle_weights(x,y,z,nodes[rhs.z].x));
            }
        }
    }
}

@compute @workgroup_size(64)
fn apply_contact(@builtin(global_invocation_id) id:vec3u) {
    if (id.x>=N) { return; }
    var g=nodes[id.x].g;
    for (var c=0u; c<3u; c++) { g[c]+=bitcast<f32>(atomicLoad(&forces[id.x*3u+c])); }
    nodes[id.x].g=g;
}
