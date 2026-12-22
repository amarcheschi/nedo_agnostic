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
fn gelu(x: vec4f) -> vec4f {
    let t = vec4f(1) / (vec4f(1) + 0.23164189 * abs(x));
    let p = ((((1.061405429*t - vec4f(1.453152027))*t + vec4f(1.421413741))*t - vec4f(0.284496736))*t + vec4f(0.254829592))*t;
    return 0.5 * x * (vec4f(1) + sign(x) * (vec4f(1) - p * exp(-0.5*x*x)));
}

// A lane owns one output channel for four independent vertices. Keep the
// feature dimension contiguous across lanes and broadcast each weight once.
var<workgroup> features: array<vec4f, 96>;
var<workgroup> values: array<vec4f, 96>;
var<workgroup> expanded: array<vec4f, 384>;

fn linear4(c: u32, base: u32, width: u32) -> vec4f {
    var v = vec4f(w[base + 96u*width + c]);
    for (var k = 0u; k < 96u; k++) { v += features[k] * w[base + k*width + c]; }
    return v;
}

fn layer_norm(c: u32, base: u32, value: vec4f) -> vec4f {
    values[c] = value;
    workgroupBarrier();
    var mean = vec4f(0);
    for (var k = 0u; k < 96u; k++) { mean += values[k]; }
    mean /= 96.0;
    var variance = vec4f(0);
    for (var k = 0u; k < 96u; k++) {
        let delta = values[k] - mean;
        variance += delta*delta;
    }
    workgroupBarrier();
    return (value - mean) * inverseSqrt(variance/96.0 + 1e-5) * w[base+c] + vec4f(w[base+96u+c]);
}

fn input_channel(i:u32, c:u32) -> f32 {
    let h = history[part(i)];
    let inputs = array<vec3f, 3>(nodes[i].g/h.rms, nodes[i].prev_g/h.rms,
                                 nodes[i].prev_dx / exp(h.log_scale));
    var val = w[input_encoder_0 + 864u + c];
    for (var k = 0u; k < 9u; k++) {
        let f = clamp(inputs[k/3u][k%3u], -100.0, 100.0);
        val += 10.0 * tanh(0.1*f) * w[input_encoder_0 + 96u*k + c];
    }
    return silu(val);
}

@compute @workgroup_size(96)
fn encode(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) c: u32) {
    let i = group.x*4u;
    // Pad the final tile by repeating a valid row; only real rows are written.
    features[c] = vec4f(input_channel(i,c), input_channel(min(i+1u,N-1u),c),
                        input_channel(min(i+2u,N-1u),c), input_channel(min(i+3u,N-1u),c));
    workgroupBarrier();
    let x = linear4(c, input_encoder_2, 96u);
    let norm = layer_norm(c, blocks_0_norm1, x);
    for (var j = 0u; j < min(4u,N-i); j++) {
        encoded[(i+j)*96u+c] = vec2f(x[j],norm[j]);
    }
}

fn gather(i:u32, c:u32) -> f32 {
    var sum = 0.0;
    for (var j = graph[i]; j < graph[i+1u]; j++) { sum += encoded[graph[j]*96u+c].y; }
    return sum / f32(graph[i+1u] - graph[i]);
}

@compute @workgroup_size(96)
fn propagate(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) c: u32) {
    let i = group.x*4u;
    let i1 = min(i+1u,N-1u); let i2 = min(i+2u,N-1u); let i3 = min(i+3u,N-1u);
    features[c] = vec4f(gather(i,c),gather(i1,c),gather(i2,c),gather(i3,c));
    workgroupBarrier();
    let skip = vec4f(encoded[i*96u+c].x,encoded[i1*96u+c].x,
                     encoded[i2*96u+c].x,encoded[i3*96u+c].x);
    let residual = skip + linear4(c, blocks_0_projection, 96u);
    features[c] = layer_norm(c, blocks_0_norm2, residual);
    workgroupBarrier();
    for (var j = c; j < 384u; j += 96u) { expanded[j] = gelu(linear4(j, blocks_0_mlp_0, 384u)); }
    workgroupBarrier();
    var y = vec4f(w[blocks_0_mlp_2 + 384u*96u + c]);
    for (var k = 0u; k < 384u; k++) { y += expanded[k] * w[blocks_0_mlp_2 + k*96u+c]; }
    let h = layer_norm(c, output_norm, residual + y);
    for (var j = 0u; j < min(4u,N-i); j++) { hidden[(i+j)*96u+c] = h[j]; }
    features[c] = h;
    workgroupBarrier();
    let d = linear4(c, direction_head_0, 96u);
    workgroupBarrier();
    features[c] = d / (vec4f(1) + exp(-d));
    workgroupBarrier();
    if (c < 3u) { values[c] = tanh(linear4(c, direction_head_2, 3u)); }
    workgroupBarrier();
    if (c < min(4u,N-i)) { nodes[i+c].direction = vec3f(values[0][c],values[1][c],values[2][c]); }
}

fn linear(c: u32, base: u32, width: u32) -> f32 {
    var v = w[base + 96u*width + c];
    for (var k = 0u; k < 96u; k++) { v += a[k] * w[base + k*width + c]; }
    return v;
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

fn hidden_sum(c: u32, first: u32, end: u32) -> f32 {
    var sum = 0.0;
    for (var i = first; i < end; i++) { sum += hidden[i*96u+c]; }
    return sum;
}

// Start a fresh block at the cloth/body boundary, even for a short cloth tail.
// Partial sums live past the input rows, so groups never overwrite other inputs.
@compute @workgroup_size(96)
fn control_partials(@builtin(local_invocation_index) c: u32, @builtin(workgroup_id) group: vec3u) {
    let body = group.x >= CLOTH_BLOCKS;
    let block = group.x - select(0u, CLOTH_BLOCKS, body);
    let first = select(0u, NC, body) + block * CONTROL_BLOCK;
    let end = min(first + CONTROL_BLOCK, select(NC, N, body));
    hidden[(N + group.x)*96u+c] = hidden_sum(c, first, end);
}

@compute @workgroup_size(96)
fn control(@builtin(local_invocation_index) c: u32, @builtin(workgroup_id) group: vec3u) {
    let body = group.x == 1u;
    var first = select(0u, NC, body);
    var end = select(NC, N, body);
    let count = end - first;
    if (CONTROL_PARTIALS != 0u) {
        first = N + select(0u, CLOTH_BLOCKS, body);
        end = N + select(CLOTH_BLOCKS, CONTROL_PARTIALS, body);
    }
    a[c] = hidden_sum(c, first, end) / f32(count);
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
