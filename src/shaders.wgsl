// Liquid Glass — optical model ported from al1h3n/liquid-rust
// (https://github.com/al1h3n/liquid-rust) and its shader-math reference
// (https://github.com/al1h3n/apple-skills/blob/main/skills/liquid-glass/references/shader-math.md),
// calibrated against Apple's iOS 26/27 Figma kit:
//
//  * squircle (superellipse, G2-continuous) corners fitted to Figma smoothing:
//      extent = r*(1 + 0.42s + 0.18s^2),  n = 2 + 0.95s + 0.6s^2     (s = 0.6 -> n = 2.79)
//  * bevel profile h(t) = (1-(1-t)^n)^(1/n), slope via the atan form (no asin NaN at rim)
//  * Snell's law, eta = 1.5, per-channel dispersion (eta shifts) inside the bevel only
//  * lit rim line  exp(d / (0.25pt*(1+splay)))  driven by dot(normal, to_light)
//  * coverage = clamp(0.5 - d) since the SDF gradient is unit-length by construction
//
// Optimisations vs the full library: one backdrop pass + one composite pass per frame,
// no blur pyramid (a 5-tap frost in the flat centre; the bevel stays sharp, as Apple does),
// dispersion only inside the bevel (3 taps there, 5 in centre, 1 outside glass).

struct U {
    res:     vec4f, // xy: pixels, z: 1/width, w: 1/height
    panel_c: vec4f, // xy: centre px, zw: half-size px
    params:  vec4f, // x: bevel depth px, y: profile n, z: refraction 0..1, w: dispersion 0..1
    tone:    vec4f, // x: frost px, y: lift, z: white-mix, w: luminance-mix toward face grey
    tint:    vec4f, // rgb: tint colour, a: tint amount
    light:   vec4f, // x: angle rad, y: intensity, z: splay, w: shadow strength
    corner:  vec4f, // x: panel extent px, y: exponent n, z: lens extent px, w: lens half-min
    lens_c:  vec4f, // xy: centre px, zw: half-size px
    misc:    vec4f, // x: time s, y: saturation boost, z: rim scale, w: unused
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex_sampler: sampler;
@group(0) @binding(2) var backdrop: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}

// ---------- animated backdrop (the "wallpaper" the glass bends) ----------
fn backdrop_col(p: vec2f, t: f32) -> vec3f {
    let uv = p * u.res.zw;
    // slow drifting colour blobs — the features that make lensing obvious
    var c = vec3f(0.10, 0.12, 0.30);
    let blobs = array<vec4f, 4>(
        vec4f(0.22 + 0.10 * sin(t * 0.21), 0.30 + 0.08 * cos(t * 0.17), 0.34, 0.0),
        vec4f(0.78 + 0.08 * cos(t * 0.13), 0.62 + 0.10 * sin(t * 0.19), 0.30, 1.0),
        vec4f(0.55 + 0.12 * sin(t * 0.11 + 2.0), 0.85, 0.28, 2.0),
        vec4f(0.30, 0.12 + 0.06 * sin(t * 0.23), 0.22, 3.0),
    );
    let palette = array<vec3f, 4>(
        vec3f(0.95, 0.35, 0.55), vec3f(0.20, 0.75, 0.95),
        vec3f(1.00, 0.65, 0.20), vec3f(0.35, 0.95, 0.55),
    );
    for (var k = 0u; k < 4u; k++) {
        let b = blobs[k];
        let d = length((uv - b.xy) * vec2f(1.6, 1.0));
        c += palette[k] * 0.55 * (1.0 - smoothstep(0.0, b.z, d));
    }
    // fine grid + stripes: high spatial frequency so refraction reads at a glance
    let g = abs(fract(uv * vec2f(46.0, 34.0)) - 0.5);
    let grid = smoothstep(0.48, 0.5, max(g.x, g.y));
    let stripe = step(0.5, fract(uv.y * 60.0 + uv.x * 6.0));
    c = mix(c, vec3f(1.0), grid * 0.28);
    c += vec3f(0.06, 0.05, 0.03) * stripe;
    return clamp(c, vec3f(0.0), vec3f(1.3));
}

@fragment
fn backdrop_fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return vec4f(backdrop_col(pos.xy, u.misc.x), 1.0);
}

// ---------- squircle-corner SDF with analytic normal (G2 corners) ----------
fn sdg_squircle(p: vec2f, half: vec2f, extent: f32, n: f32) -> vec3f {
    let sg = select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
    let q = abs(p) - (half - vec2f(extent));
    if (q.x > 0.0 && q.y > 0.0) {
        // superellipse corner, divided by |grad| so it is a true distance at the edge
        let qq = max(q, vec2f(1e-7));
        let inf = pow(pow(qq.x, n) + pow(qq.y, n), 1.0 / n);
        let grad = pow(qq / inf, vec2f(n - 1.0));
        let gl = length(grad);
        return vec3f((inf - extent) / gl, sg * grad / gl);
    }
    let g = max(q.x, q.y);
    if (g > 0.0) {
        // straight-edge band (one component > 0): distance to that edge line
        let ax = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), q.x > q.y);
        return vec3f(g - extent, sg * ax);
    }
    // interior: soften the normal across corner diagonals (soft = 0.35 * bevel depth)
    let soft = max(u.params.x * 0.35, 1e-3);
    let e = exp((q - vec2f(g)) / soft);
    return vec3f(g - extent, sg * normalize(e));
}

// ---------- bevel optics (reference §3) ----------
fn bevel_slope(t: f32, n: f32) -> f32 {
    let uu = 1.0 - clamp(t, 0.0, 1.0);
    let un = pow(uu, n);
    return (un / max(uu, 1e-5)) * pow(max(1.0 - un, 1e-5), 1.0 / n - 1.0);
}

fn refract_offset(slope: f32, eta: f32) -> f32 {
    let theta = atan(slope); // atan form: slope ~5600 at the rim would NaN asin(slope/sqrt(1+slope^2))
    return tan(theta - asin(clamp(sin(theta) / eta, -1.0, 1.0)));
}

fn sample_at(px: vec2f) -> vec3f {
    var uv = px * u.res.zw;
    if (u.misc.w > 0.5) {
        // backdrop is a capture of the real screen: lens_c.xy = window screen pos,
        // lens_c.zw = capture origin on screen. Refraction stays registered to
        // the desktop even while the window is being dragged.
        let tex_sz = vec2f(textureDimensions(backdrop));
        uv = (u.lens_c.xy + px - u.lens_c.zw) / tex_sz;
    }
    return textureSampleLevel(backdrop, tex_sampler, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
}

fn frosted(px: vec2f, sigma: f32, sharp: vec3f) -> vec3f {
    if (sigma < 0.05) { return sharp; }
    let r = vec2f(sigma) * u.res.zw;
    var c = sharp * 0.4;
    c += sample_at(px + vec2f( r.x, 0.0)) * 0.15;
    c += sample_at(px + vec2f(-r.x, 0.0)) * 0.15;
    c += sample_at(px + vec2f(0.0,  r.y)) * 0.15;
    c += sample_at(px + vec2f(0.0, -r.y)) * 0.15;
    return c;
}

fn set_lum(c: vec3f, lum_target: f32) -> vec3f {
    let d = lum_target - dot(c, vec3f(0.3, 0.59, 0.11));
    return c + vec3f(d);
}

fn glass(px: vec2f, centre: vec2f, half: vec2f, extent: f32, depth_mul: f32, over: vec3f) -> vec3f {
    let p = px - centre;
    let sdg = sdg_squircle(p, half, extent, u.corner.y);
    let d = sdg.x;
    let coverage = clamp(0.5 - d, 0.0, 1.0);
    if (coverage <= 0.0) { return over; }
    let nrm = normalize(sdg.yz + vec2f(1e-6));

    let depth = min(u.params.x * depth_mul, min(half.x, half.y));
    let t = clamp(-d / max(depth, 1e-4), 0.0, 1.0);
    var col: vec3f;
    if (t < 1.0) {
        // bevel: Snell refraction, per-channel dispersion, sharp (frost would wash the bend)
        let slope = bevel_slope(t, u.params.y);
        let disp = u.params.w * 0.06 * depth_mul;
        let off_r = u.params.z * depth * refract_offset(slope, 1.5 * (1.0 - disp));
        let off_g = u.params.z * depth * refract_offset(slope, 1.5);
        let off_b = u.params.z * depth * refract_offset(slope, 1.5 * (1.0 + disp));
        col = vec3f(
            sample_at(px - nrm * off_r).r,
            sample_at(px - nrm * off_g).g,
            sample_at(px - nrm * off_b).b,
        );
        // Fresnel (Schlick) env reflection grows as the bevel surface turns edge-on
        let nz = 1.0 / sqrt(1.0 + slope * slope);
        let fres = 0.04 + 0.96 * pow(1.0 - nz, 5.0);
        col += vec3f(1.0) * fres * 0.15;
    } else {
        col = frosted(px, u.tone.x, sample_at(px));
    }

    // kit tone fills in sRGB-ENCODED space (reference §5: Figma does them there;
    // a lift of 0.063 encoded is ~0.02 linear on dark content, not 0.063)
    var e = pow(max(col, vec3f(0.0)), vec3f(1.0 / 2.2));
    let lum = dot(e, vec3f(0.3, 0.59, 0.11));
    let sat = dot(e, vec3f(0.299, 0.587, 0.114));
    e = mix(vec3f(sat), e, u.misc.y);
    e = clamp(e + vec3f(u.tone.y), vec3f(0.0), vec3f(1.0));
    e = mix(e, set_lum(e, 0.62), u.tone.w);
    e = mix(e, vec3f(1.0), u.tone.z * (1.0 - smoothstep(0.0, 0.8, lum)) * 0.9 + u.tone.z * 0.1);
    // stained-glass tint (never fully opaque: a trace of backdrop colour stays)
    e = mix(e, u.tint.rgb, clamp(u.tint.a, 0.0, 0.85));

    // lit rim line (reference §7): crisp, directional, splay-widened
    let to_light = vec2f(sin(u.light.x), -cos(u.light.x));
    let facing = dot(nrm, to_light);
    let splay = u.light.z;
    var dir = splay + (1.0 - splay) * facing * facing;
    if (facing < 0.0) { dir = splay + (0.4 - splay) * facing * facing; }
    let vivid = mix(vec3f(sat), e, 2.2);
    let hl = vivid * 1.45 + 0.05;
    let line = exp(d / max(0.30 * (1.0 + splay), 1e-4));
    e = mix(e, hl, clamp(line * dir * u.light.y * u.misc.z, 0.0, 1.0));
    col = pow(max(e, vec3f(0.0)), vec3f(2.2));
    // opposite-side inner shade
    col *= 1.0 - exp(d / 10.0) * max(-facing, 0.0) * 0.10;

    return mix(over, col, coverage);
}

// The window itself is the glass shape: half-size = half the surface, so the
// bevel + squircle corners sit exactly on the window's own edges. Outside the
// shape the output is fully transparent (premultiplied) and the desktop shows
// through the corner cutouts.
@fragment
fn glass_fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let px = pos.xy;
    let centre = u.res.xy * 0.5;
    let half = u.res.xy * 0.5;
    let sdg = sdg_squircle(px - centre, half, u.corner.x, u.corner.y);
    let coverage = clamp(0.5 - sdg.x, 0.0, 1.0);
    if (coverage <= 0.0) {
        return vec4f(0.0);
    }
    // Blend edge pixels toward the backdrop itself (not black): no dark fringe
    // where the surface alpha is opaque and the window region does the clipping.
    let col = glass(px, centre, half, u.corner.x, 1.0, sample_at(px));
    return vec4f(col, coverage);
}
