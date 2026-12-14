use super::{QuadGl, Vertex};
pub use miniquad::QuadStreams;
use miniquad::{RenderingBackend, TextureId};

/// One transient quad value. Persistent CPU and GPU storage use QuadStreams.
#[derive(Clone, Copy)]
pub struct TexturedQuad {
    positions: [[f32; 2]; 4],
    uv: [f32; 4],
    rgba: u32,
}

impl TexturedQuad {
    pub const fn new(positions: [[f32; 2]; 4], uv: [f32; 4], rgba: [u8; 4]) -> Self {
        Self {
            positions,
            uv,
            rgba: u32::from_le_bytes(rgba),
        }
    }

    pub fn vertices(self) -> [Vertex; 4] {
        let [u0, v0, u1, v1] = self.uv;
        let uv = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
        std::array::from_fn(|corner| Vertex {
            position: glam::Vec2::from_array(self.positions[corner]).extend(0.),
            uv: glam::Vec2::from_array(uv[corner]),
            color: self.rgba.to_le_bytes(),
            normal: glam::Vec4::ZERO,
        })
    }

    pub fn append_to(self, streams: &mut QuadStreams) {
        streams.push(self.positions, self.uv, self.rgba, 0);
    }
}

pub fn quad_vertices(streams: &QuadStreams, index: usize) -> [Vertex; 4] {
    let a = streams.corners01[index].0;
    let b = streams.corners23[index].0;
    TexturedQuad {
        positions: [[a[0], a[1]], [a[2], a[3]], [b[0], b[1]], [b[2], b[3]]],
        uv: streams.uv[index].0,
        rgba: streams.objects[index].0[0],
    }
    .vertices()
}

impl QuadGl {
    #[cfg(not(all(
        feature = "vulkan",
        any(windows, all(target_os = "linux", not(target_env = "ohos")))
    )))]
    pub(crate) fn draw_textured_quads<'a>(
        &mut self,
        _ctx: &mut dyn RenderingBackend,
        _projection: glam::Mat4,
        _batches: impl Iterator<Item = (TextureId, &'a QuadStreams)> + Clone,
    ) -> bool {
        false
    }
}

#[cfg(all(
    feature = "vulkan",
    any(windows, all(target_os = "linux", not(target_env = "ohos")))
))]
pub(crate) mod vulkan {
    use super::{QuadGl, QuadStreams, RenderingBackend, TextureId};
    use crate::quad_gl::{apply_viewport_and_clip, shader, DrawMode};
    use miniquad::{
        vulkan::{VulkanContext, QUAD_STORAGE_BINDINGS},
        BlendFactor, BlendState, BlendValue, Equation, PassAction, Pipeline, PipelineParams,
        ShaderError, MAX_SHADERSTAGE_IMAGES,
    };

    pub(crate) struct QuadCommand {
        first: usize,
        count: usize,
        textures: [TextureId; MAX_SHADERSTAGE_IMAGES],
    }

    impl QuadGl {
        pub(crate) fn draw_textured_quads<'a>(
            &mut self,
            ctx: &mut dyn RenderingBackend,
            projection: glam::Mat4,
            batches: impl Iterator<Item = (TextureId, &'a QuadStreams)> + Clone,
        ) -> bool {
            if self.state.pipeline.is_some()
                || self.state.depth_test_enable
                || self.state.capture
                || self.state.draw_mode != DrawMode::Triangles
            {
                return false;
            }
            let Some(indices) = self.standard_quad_indices else {
                return false;
            };
            let Some(vk) = ctx.vulkan_context() else {
                return false;
            };
            let Ok(pipeline) = *self.textured_quad_pipeline.get_or_insert_with(|| {
                new_pipeline(vk).inspect_err(|err| {
                    crate::logging::warn!("Failed to load quad stream shader: {err}")
                })
            }) else {
                return false;
            };
            let capacity = self.standard_quad_count;
            let active = self.draw_pending(ctx, projection);
            let pass = self.state.render_pass;
            if active != Some(pass) {
                if active.is_some() {
                    ctx.end_render_pass();
                }
                ctx.begin_pass(pass, PassAction::Nothing);
            }
            let size = if let Some(pass) = pass {
                let (w, h) = ctx.texture_size(ctx.render_pass_texture(pass));
                (w as i32, h as i32)
            } else {
                let (w, h) = miniquad::window::screen_size();
                (w as i32, h as i32)
            };
            apply_viewport_and_clip(ctx, size, self.state.viewport, self.state.clip);
            let matrices = [
                projection.to_cols_array(),
                self.state.model().to_cols_array(),
            ];
            let commands = &mut self.quad_stream_commands;
            commands.clear();
            let count: usize = batches.clone().map(|(_, quads)| quads.len()).sum();
            let mut textures = [self.white_texture; MAX_SHADERSTAGE_IMAGES];
            let mut texture_count = 0;
            let mut first = 0;
            let mut end = 0;
            let mut last_texture = None;
            let uploads = batches
                .filter(|(_, quads)| !quads.is_empty())
                .map(|(texture, quads)| {
                    last_texture = Some(texture);
                    let slot = match textures[..texture_count]
                        .iter()
                        .position(|id| *id == texture)
                    {
                        Some(slot) => slot,
                        None => {
                            if texture_count == MAX_SHADERSTAGE_IMAGES {
                                commands.push(QuadCommand {
                                    first,
                                    count: end - first,
                                    textures,
                                });
                                first = end;
                                texture_count = 0;
                                textures.fill(self.white_texture);
                            }
                            textures[texture_count] = texture;
                            texture_count += 1;
                            texture_count - 1
                        }
                    };
                    end += quads.len();
                    (slot as u32, quads)
                });
            if count > 0 {
                let frame = ctx
                    .vulkan_context()
                    .unwrap()
                    .upload_quad_streams(count, uploads, &matrices);
                commands.push(QuadCommand {
                    first,
                    count: end - first,
                    textures,
                });
                ctx.apply_pipeline(&pipeline);
                for command in commands {
                    ctx.apply_bindings_from_slice(&[], indices, &command.textures);
                    let vk = ctx.vulkan_context().unwrap();
                    for start in (0..command.count).step_by(capacity) {
                        vk.draw_quad_streams(
                            &frame,
                            command.first + start,
                            capacity.min(command.count - start),
                        );
                    }
                }
            }
            if let Some(texture) = last_texture {
                self.state.texture = Some(texture);
            }
            ctx.end_render_pass();
            self.pipelines.garbage_collect(ctx);
            self.state.break_batching = false;
            true
        }
    }

    fn new_pipeline(vk: &mut VulkanContext) -> Result<Pipeline, ShaderError> {
        let mut vertex = include_str!("textured_quad_vertex.glsl").to_owned();
        for (index, binding) in QUAD_STORAGE_BINDINGS.iter().enumerate() {
            vertex = vertex.replace(&format!("QUAD_STREAM_{index}"), &binding.to_string());
        }
        let mut meta = shader::builtin_meta();
        meta.images = (0..MAX_SHADERSTAGE_IMAGES)
            .map(|i| format!("Texture{i}"))
            .collect();
        let samplers: String = (0..MAX_SHADERSTAGE_IMAGES)
            .map(|i| format!("uniform sampler2D Texture{i};\n"))
            .collect();
        let cases: String = (0..MAX_SHADERSTAGE_IMAGES)
            .map(|i| {
                format!("        case {i}: sampled = textureGrad(Texture{i}, uv, dx, dy); break;\n")
            })
            .collect();
        let fragment = include_str!("textured_quad_fragment.glsl")
            .replace("TEXTURE_DECLARATIONS", &samplers)
            .replace("TEXTURE_CASES", &cases);
        let shader = vk.new_shader_with_quad_streams(&vertex, &fragment, meta)?;
        Ok(vk.new_pipeline(
            &[],
            &[],
            shader,
            PipelineParams {
                color_blend: Some(BlendState::new(
                    Equation::Add,
                    BlendFactor::Value(BlendValue::SourceAlpha),
                    BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
                )),
                ..Default::default()
            },
        ))
    }
}
