//! How long the image shader takes to draw a 1600 x 1000 view of a 4096² image on each graphics
//! adapter, including Windows' software one. No window is opened.
//!   cargo run --release -p fsb_devtools -- draw_speed

use std::time::Instant;

use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

#[path = "../../../../app/src/picture/view/shader.rs"]
#[allow(dead_code)]
mod view;

pub fn main() {
    let instance = wgpu::Instance::default();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12 | wgpu::Backends::VULKAN));
    for adapter in adapters {
        let info = adapter.get_info();
        let Ok((dev, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else { continue };
        let n = 4096u32;
        let pixels: Vec<f32> = (0..n * n).map(|i| { let (x, y) = ((i % n) as f32, (i / n) as f32); 0.5 + 0.3 * (x * 0.31).sin() * (y * 0.27).cos() }).collect();
        let tex = dev.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::R32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] },
            Default::default(),
            bytemuck::cast_slice(&pixels),
        );
        let lut: Vec<u8> = (0..256u32).flat_map(|i| [i as u8, i as u8, i as u8, 255]).collect();
        let lut_tex = dev.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 256, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] },
            Default::default(),
            &lut,
        );
        let small = dev.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::R32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] });
        let array = wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() };
        let (tv, sv, lv) = (tex.create_view(&array), small.create_view(&array), lut_tex.create_view(&Default::default()));
        let target = dev.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 1600, height: 1000, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
        let tview = target.create_view(&Default::default());
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(view::SHADER.into()) });
        let pipeline = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None,
            cache: None,
        });
        for kmax in [6u32, 2, 1] {
            let u = view::Uniforms { origin: [300.0, 0.0], pps: 4.096, lo: 0.2, hi: 0.8, gamma: 1.0, cmap: 0, w: n, h: n, ts: n, ntx: 1, frame: 0, ntiles: 1, sf: 0, sw: 0, sh: 0, smooth: 0, kmax, ppsy: 4.096, mode: 0 };
            let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&u), usage: wgpu::BufferUsages::UNIFORM });
            let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tv) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&lv) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&sv) },
                ],
            });
            let mut ms = vec![];
            for _ in 0..7 {
                let t = Instant::now();
                let mut e = dev.create_command_encoder(&Default::default());
                {
                    let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &tview, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                        ..Default::default()
                    });
                    p.set_pipeline(&pipeline);
                    p.set_bind_group(0, &bind, &[]);
                    p.draw(0..3, 0..1);
                }
                queue.submit([e.finish()]);
                let _ = dev.poll(wgpu::PollType::wait_indefinitely());
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            println!("{:<34} {:?} {:?}: up to {kmax} x {kmax} samples per screen pixel: {:.1} ms per frame", info.name, info.backend, info.device_type, ms[3]);
        }
    }
}
