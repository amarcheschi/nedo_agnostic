fn fraction(num: f32, den: f32) -> f32 { return clamp(num/max(den,1e-20),0.0,1.0); }
// Dynamic writes to local vectors can force FXC to unroll the entire query loop.
fn segment_distance(p: vec3f, x: vec3f, y: vec3f) -> vec2f {
    let d = y - x;
    let t = fraction(dot(p-x,d),dot(d,d));
    let delta = p - (x + t*d);
    return vec2f(dot(delta,delta), t);
}
fn triangle_weights(p:vec3f, x:vec3f, y:vec3f, z:vec3f) -> vec4f {
    let u=y-x; let v=z-x; let n=cross(u,v); let area=dot(n,n);
    if (area > 1e-20) {
        let s=dot(cross(p-x,v),n)/area;
        let t=dot(cross(u,p-x),n)/area;
        if (min(min(s,t),1.0-s-t)>=0.0) { return vec4f(1,s+t-1.0,-s,-t); }
    }
    let ab = segment_distance(p,x,y);
    let bc = segment_distance(p,y,z);
    let ca = segment_distance(p,z,x);
    if (ab.x <= bc.x && ab.x <= ca.x) { return vec4f(1,ab.y-1.0,-ab.y,0); }
    if (bc.x <= ca.x) { return vec4f(1,0,bc.y-1.0,-bc.y); }
    return vec4f(1,-ca.y,0,ca.y-1.0);
}
