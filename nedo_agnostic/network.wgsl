// Port of zhojyu/nedo@7fdfb8c, nedo/nn/network.py (Apache-2.0).
struct Vertex {
    x: vec3f, pinned: f32,
    g: vec3f, mass: f32,
    prev_g: vec3f, prev_dx: vec3f,
    v: vec3f, prev_v: vec3f, inertial: vec3f, start: vec3f,
    direction: vec3f,
}
struct History { log_scale: vec3f, rms: f32 }
@group(0) @binding(0) var<storage, read_write> nodes: array<Vertex>;
@group(0) @binding(1) var<storage, read_write> history: array<History>;
fn part(i:u32) -> u32 { return select(0u,1u,i>=NC); }
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> graph: array<u32>;
@group(0) @binding(4) var<storage, read_write> encoded: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> hidden: array<f32>;

var<workgroup> a: array<f32, 96>;
var<workgroup> b: array<f32, 96>;
var<workgroup> wide: array<f32, 384>;

@compute @workgroup_size(96)
fn rms(@builtin(local_invocation_index) c: u32, @builtin(workgroup_id) group: vec3u) {
    let first = select(0u, NC, group.x==1u);
    let end = select(NC, N, group.x==1u);
    var peak = 0.0;
    var count = 0.0;
    for (var i = first+c; i < end; i += 96u) {
        if (nodes[i].pinned != 0.0) { nodes[i].g = vec3f(0); }
        else { count += 3.0; }
        let g = abs(nodes[i].g);
        peak = max(peak, max(g.x, max(g.y, g.z)));
    }
    a[c] = peak;
    b[c] = count;
    workgroupBarrier();
    for (var j = 0u; j < 96u; j++) { peak = max(peak, a[j]); }
    var sum = 0.0;
    for (var i = first+c; i < end; i += 96u) {
        let g = nodes[i].g / max(peak, 1.17549435e-38);
        sum += dot(g,g);
    }
    wide[c] = sum;
    workgroupBarrier();
    if (c == 0u) {
        var total = 0.0;
        var free = 0.0;
        for (var i = 0u; i < 96u; i++) { total += wide[i]; free += b[i]; }
        history[group.x].rms = max(peak * sqrt(total / max(1.0, free)), 1.17549435e-38);
    }
}

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

// Abramowitz & Stegun 7.1.26 for erf(x / sqrt(2)); WGSL lacks erf.
fn gelu(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.23164189 * abs(x));
    let p = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
    return 0.5 * x * (1.0 + sign(x) * (1.0 - p * exp(-0.5*x*x)));
}

// Every lane owns one feature channel. Read from a, publish to b.
fn linear(c: u32, base: u32, width: u32) -> f32 {
    var v = w[base + 96u*width + c];
    for (var k = 0u; k < 96u; k++) { v += a[k] * w[base + k*width + c]; }
    return v;
}

fn layer_norm(c: u32, base: u32, value: f32) -> f32 {
    b[c] = value;
    workgroupBarrier();
    var mean = 0.0;
    for (var k = 0u; k < 96u; k++) { mean += b[k]; }
    mean /= 96.0;
    var variance = 0.0;
    for (var k = 0u; k < 96u; k++) {
        let delta = b[k] - mean;
        variance += delta*delta;
    }
    workgroupBarrier();
    return (value - mean) * inverseSqrt(variance/96.0 + 1e-5) * w[base+c] + w[base+96u+c];
}

@compute @workgroup_size(96)
fn encode(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) c: u32) {
    let i = group.x;
    let inputs = array<vec3f, 3>(nodes[i].g/history[part(i)].rms, nodes[i].prev_g/history[part(i)].rms,
                                 nodes[i].prev_dx / exp(history[part(i)].log_scale));
    var val = w[input_encoder_0 + 864u + c];
    for (var k = 0u; k < 9u; k++) {
        let f = clamp(inputs[k/3u][k%3u], -100.0, 100.0);
        val += 10.0 * tanh(0.1*f) * w[input_encoder_0 + 96u*k + c];
    }
    a[c] = silu(val);
    workgroupBarrier();
    let x = linear(c, input_encoder_2, 96u);
    encoded[i*96u+c] = vec2f(x, layer_norm(c, blocks_0_norm1, x));
}

fn head(c: u32, first: u32, second: u32) -> vec3f {
    let h = silu(linear(c, first, 96u));
    workgroupBarrier();
    a[c] = h;
    workgroupBarrier();
    if (c < 3u) { b[c] = linear(c, second, 3u); }
    workgroupBarrier();
    return vec3f(b[0], b[1], b[2]);
}

@compute @workgroup_size(96)
fn propagate(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) c: u32) {
    let i = group.x;
    var sum = 0.0;
    for (var j = graph[i]; j < graph[i+1u]; j++) { sum += encoded[graph[j]*96u+c].y; }
    a[c] = sum / f32(graph[i+1u] - graph[i]);
    workgroupBarrier();
    let residual = encoded[i*96u+c].x + linear(c, blocks_0_projection, 96u);
    a[c] = layer_norm(c, blocks_0_norm2, residual);
    workgroupBarrier();
    for (var j = c; j < 384u; j += 96u) { wide[j] = gelu(linear(j, blocks_0_mlp_0, 384u)); }
    workgroupBarrier();
    var y = w[blocks_0_mlp_2 + 384u*96u + c];
    for (var k = 0u; k < 384u; k++) { y += wide[k] * w[blocks_0_mlp_2 + k*96u+c]; }
    let h = layer_norm(c, output_norm, residual + y);
    hidden[i*96u+c] = h;
    a[c] = h;
    workgroupBarrier();
    let direction = head(c, direction_head_0, direction_head_2);
    if (c == 0u) { nodes[i].direction = tanh(direction); }
}

@compute @workgroup_size(96)
fn control(@builtin(local_invocation_index) c: u32, @builtin(workgroup_id) group: vec3u) {
    let first = select(0u, NC, group.x==1u);
    let end = select(NC, N, group.x==1u);
    var sum = 0.0;
    for (var i = first; i < end; i++) { sum += hidden[i*96u+c]; }
    a[c] = sum / f32(end-first);
    workgroupBarrier();
    let change = 2.0 * tanh(0.5 * head(c, scale_head_0, scale_head_2)) - vec3f(1);
    if (c == 0u) { history[group.x].log_scale = max(vec3f(-20), history[group.x].log_scale + change); }
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= N) { return; }
    let before = nodes[i].x;
    if (nodes[i].pinned == 0.0) { nodes[i].x = before + exp(history[part(i)].log_scale) * nodes[i].direction; }
    nodes[i].prev_dx = nodes[i].x - before;
    nodes[i].prev_g = nodes[i].g;
}
