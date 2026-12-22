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

// Each level follows its children in the same storage buffer. The face/edge
// boundary may bisect a box; the query's primitive range still separates them.
const LEVEL4 = NF + NE;
const LEVEL32 = LEVEL4 + (LEVEL4+3u)/4u;
const LEVEL256 = LEVEL32 + (LEVEL4+31u)/32u;
var<workgroup> leaves: array<Bounds,64>;
var<workgroup> branches: array<Bounds,8>;

fn merge_bounds(a: Bounds, b: Bounds) -> Bounds {
    return Bounds(min(a.lo,b.lo),max(a.hi,b.hi));
}

fn refit_tile(k: u32) {
    let lane = k % 64u;
    let first = k*4u;
    let empty = Bounds(vec3f(1e38),vec3f(-1e38));
    var box = empty;
    for (var j=first; j<min(first+4u,LEVEL4); j++) {
        let bb = bounds(prim[j]);
        boxes[j] = bb;
        box = merge_bounds(box,bb);
    }
    if (first<LEVEL4) { boxes[LEVEL4+k] = box; }
    leaves[lane] = box;
    workgroupBarrier();
    if (lane<8u) {
        var branch = empty;
        for (var i=0u; i<8u; i++) { branch = merge_bounds(branch,leaves[lane*8u+i]); }
        branches[lane] = branch;
        let idx = (k/64u)*8u+lane;
        if (idx*32u<LEVEL4) { boxes[LEVEL32+idx] = branch; }
    }
    workgroupBarrier();
    if (lane==0u && first<LEVEL4) {
        var root = empty;
        for (var i=0u; i<8u; i++) { root = merge_bounds(root,branches[i]); }
        boxes[LEVEL256+k/64u] = root;
    }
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
    var first=0u; var limit=NF;
    if (ee) {
        first=NF+id.x-N+1u;
        query=prim[first-1u];
        limit=NF+NE;
    }
    let q=bounds(query);
    for (var root=first/256u; root*256u<limit; root++) {
        if (!overlap(q,boxes[LEVEL256+root])) { continue; }
        let stop=min(limit,(root+1u)*256u);
        for (var branch=max(root*8u,first/32u); branch*32u<stop; branch++) {
            if (!overlap(q,boxes[LEVEL32+branch])) { continue; }
            let end=min(stop,(branch+1u)*32u);
            for (var leaf=max(branch*8u,first/4u); leaf*4u<end; leaf++) {
                if (!overlap(q,boxes[LEVEL4+leaf])) { continue; }
                for (var j=max(leaf*4u,first); j<min(end,leaf*4u+4u); j++) {
                    if (!overlap(q,boxes[j]) || excluded(id.x,j)) { continue; }
                    let rhs=prim[j];
                    if (!BODY_SELF && query.x>=NC && rhs.x>=NC) { continue; }
                    let x=nodes[query.x].x; let y=nodes[rhs.x].x; let z=nodes[rhs.y].x;
                    if (ee) {
                        process_pair(vec4u(query.xy,rhs.xy),edge_weights(x,nodes[query.y].x,y,z),true);
                    } else {
                        process_pair(vec4u(query.x,rhs.xyz),triangle_weights(x,y,z,nodes[rhs.z].x),false);
                    }
                }
            }
        }
    }
}
