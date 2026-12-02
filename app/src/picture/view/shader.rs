//! The image shader and the numbers it is drawn with. It uses nothing else from the window,
//! so `fsb_devtools`' draw_speed builds this file too.
//!
//! Pictures coloured on the processor (saved PNGs, the clipboard, the window's own pictures) do
//! the sums at the end of `fs` in `fsb_colormaps::Look::index` (`crates/colormaps/src/look.rs`).
//! Change one and the other must change with it.

pub const SHADER: &str = r#"
struct U {
    origin: vec2<f32>,   // framebuffer position (physical px) of image pixel (0,0)'s corner
    pps: f32,            // image pixels per physical screen pixel
    lo: f32,
    hi: f32,
    gamma: f32,
    cmap: u32,
    w: u32,
    h: u32,
    ts: u32,             // tile size: images over the GPU limit are split into ts x ts tiles
    ntx: u32,            // tiles across
    frame: u32,          // frame of a series to show
    ntiles: u32,         // tiles per frame
    sf: u32,             // the shrunk copy's factor (4, more above 32k px) when one exists, else 0
    sw: u32,
    sh: u32,
    interp: u32,         // 1: interpolate when magnified (reduced previews)
    kmax: u32,           // most samples across a screen pixel when zoomed out
    ppsy: f32,           // image pixels per physical screen pixel, down
    mode: u32,           // 0: plain, 1: diverging about zero (hi is the limit), 2: log10 first (`fsb_colormaps::Mode`)
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var img: texture_2d_array<f32>;   // one layer per tile per frame
@group(0) @binding(2) var lut: texture_2d<f32>;
@group(0) @binding(3) var small: texture_2d_array<f32>;  // 4x shrunk copy, one layer per frame

// Pixel (x, y) of the current frame: find its tile (layer) and position in the tile.
fn px(q: vec2<i32>) -> f32 {
    let t = q / i32(u.ts);
    let layer = u.frame * u.ntiles + u32(t.y) * u.ntx + u32(t.x);
    return textureLoad(img, q - t * i32(u.ts), layer, 0).x;
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    // One triangle covering the whole viewport (egui sets the viewport to our rectangle).
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pp = vec2<f32>(u.pps, u.ppsy);
    let p0 = (pos.xy - vec2<f32>(0.5, 0.5) - u.origin) * pp;   // footprint corner, image px
    let wh = vec2<f32>(f32(u.w), f32(u.h));
    var v = 0.0;
    if (u.sf > 0u && u.pps > 4.0) {
        // Far out: average over the shrunk copy instead (each of its pixels is 4 x 4 already).
        // Each pixel of it weighted by how much of the footprint it covers.
        let ps0 = p0 / f32(u.sf);
        let ps1 = ps0 + min(pp / f32(u.sf), vec2<f32>(12.0, 12.0));
        let swh = vec2<f32>(f32(u.sw), f32(u.sh));
        let a = max(vec2<i32>(floor(ps0)), vec2<i32>(0, 0));
        let b = min(vec2<i32>(ceil(ps1)), vec2<i32>(swh));
        var acc = 0.0;
        var n = 0.0;
        for (var y = a.y; y < b.y; y++) {
            let wy = min(ps1.y, f32(y + 1)) - max(ps0.y, f32(y));
            for (var x = a.x; x < b.x; x++) {
                let w = wy * (min(ps1.x, f32(x + 1)) - max(ps0.x, f32(x)));
                acc += w * textureLoad(small, vec2<i32>(x, y), u.frame, 0).x;
                n += w;
            }
        }
        if (n <= 0.0) { discard; }
        v = acc / n;
    } else if (max(u.pps, u.ppsy) <= 1.0) {
        let q = (pos.xy - u.origin) * pp;
        if (q.x < 0.0 || q.y < 0.0 || q.x >= wh.x || q.y >= wh.y) { discard; }
        if (u.interp == 1u) {
            let c = clamp(q - vec2<f32>(0.5, 0.5), vec2<f32>(0.0, 0.0), wh - vec2<f32>(1.0, 1.0));
            let a = vec2<i32>(floor(c));
            let b = min(a + vec2<i32>(1, 1), vec2<i32>(wh) - vec2<i32>(1, 1));
            let f = c - floor(c);
            let top = mix(px(a), px(vec2<i32>(b.x, a.y)), f.x);
            let bot = mix(px(vec2<i32>(a.x, b.y)), px(b), f.x);
            v = mix(top, bot, f.y);
        } else {
            v = px(vec2<i32>(floor(q)));
        }
    } else {
        var acc = 0.0;
        var n = 0.0;
        if (max(u.pps, u.ppsy) <= f32(u.kmax)) {
            // The image pixels under the screen pixel's footprint, each weighted by how much of
            // it they cover: an area average, so fine detail such as a residual's noise doesn't
            // beat against the screen's pixels. Set aside: kmax x kmax point samples, evenly
            // spaced, which made a checkerboard of a noisy residual at Fit.
            let p1 = p0 + pp;
            let a = max(vec2<i32>(floor(p0)), vec2<i32>(0, 0));
            let b = min(vec2<i32>(ceil(p1)), vec2<i32>(wh));
            for (var y = a.y; y < b.y; y++) {
                let wy = min(p1.y, f32(y + 1)) - max(p0.y, f32(y));
                for (var x = a.x; x < b.x; x++) {
                    let w = wy * (min(p1.x, f32(x + 1)) - max(p0.x, f32(x)));
                    acc += w * px(vec2<i32>(x, y));
                    n += w;
                }
            }
        } else {
            // Further out than that (a picture with no shrunk copy): kmax x kmax samples spread
            // over the footprint.
            let k = i32(u.kmax);
            for (var j = 0; j < k; j++) {
                for (var i = 0; i < k; i++) {
                    let q = p0 + (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(k) * pp;
                    if (q.x >= 0.0 && q.y >= 0.0 && q.x < wh.x && q.y < wh.y) {
                        acc += px(vec2<i32>(floor(q)));
                        n += 1.0;
                    }
                }
            }
        }
        if (n <= 0.0) { discard; }
        v = acc / n;
    }
    // From here on, the same sums as `Look::index` in crates/colormaps/src/look.rs.
    if (u.mode == 1u) {
        // Diverging: zero is always the middle entry of the map.
        let s = clamp(v / max(u.hi, 1e-30), -1.0, 1.0);
        let m = sign(s) * pow(abs(s), u.gamma);
        let d = textureLoad(lut, vec2<i32>(i32(round((m + 1.0) * 255.0)), i32(u.cmap)), 0);
        return vec4<f32>(d.rgb, 1.0);
    }
    if (u.mode == 2u) {
        v = log(max(v, 1e-30)) / 2.302585093;
    }
    // `hi` below `lo` inverts the map.
    let span = u.hi - u.lo;
    let d = select(min(span, -1e-30), max(span, 1e-30), span >= 0.0);
    var t = clamp((v - u.lo) / d, 0.0, 1.0);
    t = pow(t, u.gamma);
    let c = textureLoad(lut, vec2<i32>(i32(t * 255.0 + 0.5), i32(u.cmap)), 0);
    return vec4<f32>(c.rgb, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub origin: [f32; 2],
    pub pps: f32,
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
    pub cmap: u32,
    pub w: u32,
    pub h: u32,
    pub ts: u32,
    pub ntx: u32,
    pub frame: u32,
    pub ntiles: u32,
    pub sf: u32,
    pub sw: u32,
    pub sh: u32,
    pub smooth: u32,
    /// Most samples across a screen pixel when zoomed out.
    pub kmax: u32,
    /// Image pixels per physical screen pixel, down. Differs from `pps` only on stretched plots.
    pub ppsy: f32,
    /// Plain, diverging or log: `fsb_colormaps::Mode` as a number.
    pub mode: u32,
}
