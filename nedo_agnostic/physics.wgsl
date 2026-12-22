// Adapted from zhojyu/nedo@7fdfb8c nedo/energy and solver/solver.py (Apache-2.0).
struct Element { ids: vec4u, dm: mat3x3f, material: vec4f }
@group(0) @binding(6) var<storage, read_write> elements: array<Element>;
@group(0) @binding(7) var<storage, read> incidence: array<u32>;
@group(0) @binding(8) var<storage, read_write> corners: array<vec4f>;

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= NC) { return; }
    nodes[i].start = nodes[i].x;
    let inertial = nodes[i].x + DAMPED_DT * nodes[i].v;
    nodes[i].inertial = inertial;
    if (nodes[i].pinned == 0.0) {
        let dy = clamp((nodes[i].prev_v.y-nodes[i].v.y)*DT, 0.0, GRAVITY*DT*DT);
        nodes[i].x = inertial - vec3f(0, dy, 0);
    }
}

fn normal_grad(n: vec3f, len: f32, g: vec3f) -> vec3f { return (g-n*dot(n,g))/len; }

fn bend(i: u32, x: vec3f, y: vec3f, z: vec3f, t: vec3f, weight: f32) {
    let u = z-x; let v = t-x; let s = t-y; let r = z-y;
    let first = cross(u,v); let second = cross(s,r); let edge = t-z;
    let l1 = length(first); let l2 = length(second); let le = length(edge);
    if (min(min(l1,l2),le) < 1e-6) {
        for (var j = 0u; j < 4u; j++) { corners[i+j] = vec4f(0); }
        return;
    }
    let n1 = first/l1; let n2 = second/l2; let tangent = edge/le;
    let axis = cross(n1,n2);
    let co = dot(n1,n2); let si = dot(tangent,axis);
    let scale = weight * atan2(si,co) / (co*co+si*si);
    let dc = -si*scale; let ds = co*scale;
    let g1 = normal_grad(n1,l1,dc*n2+ds*cross(n2,tangent));
    let g2 = normal_grad(n2,l2,dc*n1+ds*cross(tangent,n1));
    let ge = normal_grad(tangent,le,ds*axis);
    let gu = cross(v,g1); let gv = cross(g1,u);
    let gs = cross(r,g2); let gr = cross(g2,s);
    corners[i] = vec4f(-gu-gv,0); corners[i+1u] = vec4f(-gs-gr,0);
    corners[i+2u] = vec4f(gu+gr-ge,0); corners[i+3u] = vec4f(gv+gs+ge,0);
}

@compute @workgroup_size(64)
fn elasticity(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&elements)) { return; }
    let e = elements[id.x];
    let i = 4u*id.x;
    let x = nodes[e.ids.x].x; let y = nodes[e.ids.y].x;
    let z = nodes[e.ids.z].x; let t = nodes[e.ids.w].x;
    let mat = e.material;
    if (mat.w == 0.0) { bend(i,x,y,z,t,mat.x); return; }
    if (mat.w == 1.0) {
        // Vertex-to-edge stitch: E = k/2 |x - ((1-r)y + rz)|^2.
        let force = mat.x * ((x-y) - mat.y*(z-y));
        corners[i] = vec4f(force,0);
        corners[i+1u] = vec4f((mat.y-1.0)*force,0);
        corners[i+2u] = vec4f(-mat.y*force,0);
        return;
    }
    let f = mat3x3f(y-x,z-x,t-x)*e.dm;
    let normal = cross(f[0],f[1]);
    var stress: mat3x3f;
    if (mat.w == 3.0) {
        let cof = mat3x3f(cross(f[1],f[2]),cross(f[2],f[0]),normal);
        let pressure = mat.z * (dot(f[0],cof[0])-1.0-mat.y/mat.z);
        stress = mat.y*f + pressure*cof;
    } else {
        let ratio = max(1e-10, length(normal));
        let factor = (mat.z*(ratio-1.0)-mat.y)/ratio;
        stress = mat3x3f(mat.y*f[0]+factor*cross(f[1],normal),
                          mat.y*f[1]+factor*cross(normal,f[0]), vec3f(0));
    }
    let h = mat.x * stress * transpose(e.dm);
    corners[i] = vec4f(-h[0]-h[1]-h[2],0);
    for (var j = 0u; j < 3u; j++) { corners[i+1u+j] = vec4f(h[j],0); }
}

@compute @workgroup_size(64)
fn gradient(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= N) { return; }
    let p = nodes[i];
    var g = p.mass * (p.x-p.inertial)/(DT*DT) + vec3f(0,GRAVITY*p.mass,0);
    for (var j = incidence[i]; j < incidence[i+1u]; j++) { g += corners[incidence[j]].xyz; }
    if (FLOOR_ON && i < NC && p.x.y < FLOOR_Y+0.002) {
        let depth = FLOOR_Y+0.002-p.x.y;
        let load = 1000.0*depth*depth/0.002;
        let slip = vec3f(p.x.x-p.start.x,0,p.x.z-p.start.z);
        let ratio = min(length(slip)/(0.01*DT), 1.0);
        g += 0.6*load*ratio*(2.0-ratio)*slip/max(length(slip),1e-20) - vec3f(0,load,0);
    }
    nodes[i].g = g;
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= NC) { return; }
    nodes[i].prev_v = nodes[i].v;
    nodes[i].v = (nodes[i].x-nodes[i].start)/DT;
}
