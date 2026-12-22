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

// A lane owns one output channel for four (encode) or eight (propagate)
// independent vertices. Keep the feature dimension contiguous across lanes
// and broadcast each weight once.
var<workgroup> features: array<vec4f, 96>;
var<workgroup> features1: array<vec4f, 96>;
var<workgroup> values: array<vec4f, 96>;
var<workgroup> values1: array<vec4f, 96>;

fn linear4(c: u32, base: u32, width: u32) -> vec4f {
    var v = vec4f(w[base + 96u*width + c]);
    for (var k = 0u; k < 96u; k += 4u) {
        let w0 = w[base + (k + 0u)*width + c];
        let w1 = w[base + (k + 1u)*width + c];
        let w2 = w[base + (k + 2u)*width + c];
        let w3 = w[base + (k + 3u)*width + c];
        v = fma(features[k + 0u], vec4f(w0), v);
        v = fma(features[k + 1u], vec4f(w1), v);
        v = fma(features[k + 2u], vec4f(w2), v);
        v = fma(features[k + 3u], vec4f(w3), v);
    }
    return v;
}

fn reduce_sum96_v4(c: u32, val: vec4f) -> vec4f {
    values[c] = val;
    workgroupBarrier();
    var s = val;
    if (c < 32u) {
        s += values[c + 64u];
        values[c] = s;
    }
    workgroupBarrier();
    if (c < 32u) { s += values[c + 32u]; values[c] = s; } workgroupBarrier();
    if (c < 16u) { s += values[c + 16u]; values[c] = s; } workgroupBarrier();
    if (c < 8u)  { s += values[c + 8u];  values[c] = s; } workgroupBarrier();
    if (c < 4u)  { s += values[c + 4u];  values[c] = s; } workgroupBarrier();
    if (c < 2u)  { s += values[c + 2u];  values[c] = s; } workgroupBarrier();
    if (c < 1u)  { s += values[c + 1u];  values[c] = s; } workgroupBarrier();
    let total = values[0u];
    workgroupBarrier();
    return total;
}

fn layer_norm(c: u32, base: u32, value: vec4f) -> vec4f {
    let mean = reduce_sum96_v4(c, value) * (1.0 / 96.0);
    let delta = value - mean;
    let variance = reduce_sum96_v4(c, delta * delta) * (1.0 / 96.0);
    return fma(delta * inverseSqrt(variance + 1e-5), vec4f(w[base + c]), vec4f(w[base + 96u + c]));
}

struct Vec8 { a: vec4f, b: vec4f }

fn reduce_sum96_v8(c: u32, val: Vec8) -> Vec8 {
    values[c] = val.a;
    values1[c] = val.b;
    workgroupBarrier();
    var sa = val.a;
    var sb = val.b;
    if (c < 32u) {
        sa += values[c + 64u]; values[c] = sa;
        sb += values1[c + 64u]; values1[c] = sb;
    }
    workgroupBarrier();
    if (c < 32u) { sa += values[c + 32u]; values[c] = sa; sb += values1[c + 32u]; values1[c] = sb; } workgroupBarrier();
    if (c < 16u) { sa += values[c + 16u]; values[c] = sa; sb += values1[c + 16u]; values1[c] = sb; } workgroupBarrier();
    if (c < 8u)  { sa += values[c + 8u];  values[c] = sa; sb += values1[c + 8u];  values1[c] = sb; } workgroupBarrier();
    if (c < 4u)  { sa += values[c + 4u];  values[c] = sa; sb += values1[c + 4u];  values1[c] = sb; } workgroupBarrier();
    if (c < 2u)  { sa += values[c + 2u];  values[c] = sa; sb += values1[c + 2u];  values1[c] = sb; } workgroupBarrier();
    if (c < 1u)  { sa += values[c + 1u];  values[c] = sa; sb += values1[c + 1u];  values1[c] = sb; } workgroupBarrier();
    let total = Vec8(values[0u], values1[0u]);
    workgroupBarrier();
    return total;
}

fn layer_norm8(c: u32, base: u32, val: Vec8) -> Vec8 {
    let sum = reduce_sum96_v8(c, val);
    let da = val.a - sum.a * (1.0 / 96.0);
    let db = val.b - sum.b * (1.0 / 96.0);
    let vs = reduce_sum96_v8(c, Vec8(da * da, db * db));
    let lg = vec4f(w[base + c]);
    let lb = vec4f(w[base + 96u + c]);
    return Vec8(
        fma(da * inverseSqrt(vs.a * (1.0 / 96.0) + 1e-5), lg, lb),
        fma(db * inverseSqrt(vs.b * (1.0 / 96.0) + 1e-5), lg, lb),
    );
}

fn linear8_f(c: u32, base: u32, width: u32) -> Vec8 {
    let b = vec4f(w[base + 96u*width + c]);
    var a0 = b;
    var a1 = b;
    for (var k = 0u; k < 96u; k += 4u) {
        let w0 = vec4f(w[base + (k + 0u)*width + c]);
        let w1 = vec4f(w[base + (k + 1u)*width + c]);
        let w2 = vec4f(w[base + (k + 2u)*width + c]);
        let w3 = vec4f(w[base + (k + 3u)*width + c]);
        a0 = fma(features[k + 0u], w0, a0); a1 = fma(features1[k + 0u], w0, a1);
        a0 = fma(features[k + 1u], w1, a0); a1 = fma(features1[k + 1u], w1, a1);
        a0 = fma(features[k + 2u], w2, a0); a1 = fma(features1[k + 2u], w2, a1);
        a0 = fma(features[k + 3u], w3, a0); a1 = fma(features1[k + 3u], w3, a1);
    }
    return Vec8(a0, a1);
}

fn linear8_mlp_up(c: u32, off: u32) -> Vec8 {
    let b = vec4f(w[blocks_0_mlp_0 + 96u*384u + off + c]);
    var a0 = b;
    var a1 = b;
    for (var k = 0u; k < 96u; k += 4u) {
        let w0 = vec4f(w[blocks_0_mlp_0 + (k + 0u)*384u + off + c]);
        let w1 = vec4f(w[blocks_0_mlp_0 + (k + 1u)*384u + off + c]);
        let w2 = vec4f(w[blocks_0_mlp_0 + (k + 2u)*384u + off + c]);
        let w3 = vec4f(w[blocks_0_mlp_0 + (k + 3u)*384u + off + c]);
        a0 = fma(features[k + 0u], w0, a0); a1 = fma(features1[k + 0u], w0, a1);
        a0 = fma(features[k + 1u], w1, a0); a1 = fma(features1[k + 1u], w1, a1);
        a0 = fma(features[k + 2u], w2, a0); a1 = fma(features1[k + 2u], w2, a1);
        a0 = fma(features[k + 3u], w3, a0); a1 = fma(features1[k + 3u], w3, a1);
    }
    return Vec8(gelu(a0), gelu(a1));
}

fn linear8_mlp_down(c: u32, off: u32, acc: Vec8) -> Vec8 {
    var a0 = acc.a;
    var a1 = acc.b;
    for (var k = 0u; k < 96u; k += 4u) {
        let w0 = vec4f(w[blocks_0_mlp_2 + (off + k + 0u)*96u + c]);
        let w1 = vec4f(w[blocks_0_mlp_2 + (off + k + 1u)*96u + c]);
        let w2 = vec4f(w[blocks_0_mlp_2 + (off + k + 2u)*96u + c]);
        let w3 = vec4f(w[blocks_0_mlp_2 + (off + k + 3u)*96u + c]);
        a0 = fma(values[k + 0u], w0, a0); a1 = fma(values1[k + 0u], w0, a1);
        a0 = fma(values[k + 1u], w1, a0); a1 = fma(values1[k + 1u], w1, a1);
        a0 = fma(values[k + 2u], w2, a0); a1 = fma(values1[k + 2u], w2, a1);
        a0 = fma(values[k + 3u], w3, a0); a1 = fma(values1[k + 3u], w3, a1);
    }
    return Vec8(a0, a1);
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
    let i = group.x * 8u;
    let i0 = min(i + 0u, N - 1u); let i1 = min(i + 1u, N - 1u);
    let i2 = min(i + 2u, N - 1u); let i3 = min(i + 3u, N - 1u);
    let i4 = min(i + 4u, N - 1u); let i5 = min(i + 5u, N - 1u);
    let i6 = min(i + 6u, N - 1u); let i7 = min(i + 7u, N - 1u);
    features[c]  = vec4f(gather(i0, c), gather(i1, c), gather(i2, c), gather(i3, c));
    features1[c] = vec4f(gather(i4, c), gather(i5, c), gather(i6, c), gather(i7, c));
    workgroupBarrier();
    let skip = Vec8(
        vec4f(encoded[i0*96u + c].x, encoded[i1*96u + c].x, encoded[i2*96u + c].x, encoded[i3*96u + c].x),
        vec4f(encoded[i4*96u + c].x, encoded[i5*96u + c].x, encoded[i6*96u + c].x, encoded[i7*96u + c].x),
    );
    let proj = linear8_f(c, blocks_0_projection, 96u);
    let residual = Vec8(skip.a + proj.a, skip.b + proj.b);
    let ln1 = layer_norm8(c, blocks_0_norm2, residual);
    features[c] = ln1.a;
    features1[c] = ln1.b;
    workgroupBarrier();
    let mb = vec4f(w[blocks_0_mlp_2 + 384u*96u + c]);
    var y = Vec8(mb, mb);
    for (var ch = 0u; ch < 4u; ch++) {
        let off = ch * 96u;
        let act = linear8_mlp_up(c, off);
        values[c] = act.a;
        values1[c] = act.b;
        workgroupBarrier();
        y = linear8_mlp_down(c, off, y);
        workgroupBarrier();
    }
    let h = layer_norm8(c, output_norm, Vec8(residual.a + y.a, residual.b + y.b));
    for (var j = 0u; j < 4u; j++) {
        if (i + j < N) { hidden[(i + j)*96u + c] = h.a[j]; }
        if (i + 4u + j < N) { hidden[(i + 4u + j)*96u + c] = h.b[j]; }
    }
    features[c] = h.a;
    features1[c] = h.b;
    workgroupBarrier();
    let d = linear8_f(c, direction_head_0, 96u);
    values[c]  = d.a / (vec4f(1.0) + exp(-d.a));
    values1[c] = d.b / (vec4f(1.0) + exp(-d.b));
    workgroupBarrier();
    if (c < 3u) {
        let b2 = vec4f(w[direction_head_2 + 96u*3u + c]);
        var d0 = b2;
        var d1 = b2;
        for (var k = 0u; k < 96u; k += 4u) {
            let w0 = vec4f(w[direction_head_2 + (k + 0u)*3u + c]);
            let w1 = vec4f(w[direction_head_2 + (k + 1u)*3u + c]);
            let w2 = vec4f(w[direction_head_2 + (k + 2u)*3u + c]);
            let w3 = vec4f(w[direction_head_2 + (k + 3u)*3u + c]);
            d0 = fma(values[k + 0u], w0, d0); d1 = fma(values1[k + 0u], w0, d1);
            d0 = fma(values[k + 1u], w1, d0); d1 = fma(values1[k + 1u], w1, d1);
            d0 = fma(values[k + 2u], w2, d0); d1 = fma(values1[k + 2u], w2, d1);
            d0 = fma(values[k + 3u], w3, d0); d1 = fma(values1[k + 3u], w3, d1);
        }
        features[c] = tanh(d0);
        features1[c] = tanh(d1);
    }
    workgroupBarrier();
    if (c < 4u && i + c < N) {
        nodes[i + c].direction = vec3f(features[0u][c], features[1u][c], features[2u][c]);
    }
    if (c < 4u && i + 4u + c < N) {
        nodes[i + 4u + c].direction = vec3f(features1[0u][c], features1[1u][c], features1[2u][c]);
    }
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
