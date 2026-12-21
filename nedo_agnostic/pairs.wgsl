// VT/EE pair traversal adapted from zhojyu/nedo@7fdfb8c, Apache-2.0.
struct Bounds { lo: vec3f, hi: vec3f }
@group(0) @binding(9) var<storage, read> prim: array<vec4u>;
@group(0) @binding(10) var<storage, read_write> boxes: array<Bounds>;
@group(0) @binding(11) var<storage, read_write> accum: array<atomic<u32>>;

fn bounds(ids: vec4u) -> Bounds {
    let x = nodes[ids.x].x; let y = nodes[ids.y].x; let z = nodes[ids.z].x;
    let box = Bounds(min(min(x,y),z), max(max(x,y),z));
    if (!SWEPT) { return box; }
    let u = x + nodes[ids.x].direction;
    let v = y + nodes[ids.y].direction;
    let w_end = z + nodes[ids.z].direction;
    return Bounds(min(box.lo,min(min(u,v),w_end)), max(box.hi,max(max(u,v),w_end)));
}
fn overlap(q: Bounds, box: Bounds) -> bool {
    return all(q.hi + RADIUS >= box.lo) && all(q.lo - RADIUS <= box.hi);
}

// 32 spatially grouped primitives per box; refit to the current iterate.
fn refit_tile(k: u32) {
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

@group(0) @binding(12) var<storage, read> exclusions: array<u32>;

fn excluded(row: u32, primitive: u32) -> bool {
    var lo = exclusions[row];
    var hi = exclusions[row+1u];
    while (lo < hi) {
        let mid = lo+(hi-lo)/2u;
        let value = exclusions[mid];
        if (value == primitive) { return true; }
        if (value < primitive) { lo = mid+1u; } else { hi = mid; }
    }
    return false;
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


fn query_pairs(id:vec3u) {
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
            if (!overlap(q,bounds(rhs)) || excluded(id.x,j)) { continue; }
            let x=nodes[query.x].x; let y=nodes[rhs.x].x; let z=nodes[rhs.y].x;
            if (ee) {
                process_pair(vec4u(query.xy,rhs.xy),edge_weights(x,nodes[query.y].x,y,z),true);
            } else {
                process_pair(vec4u(query.x,rhs.xyz),triangle_weights(x,y,z,nodes[rhs.z].x),false);
            }
        }
    }
}
