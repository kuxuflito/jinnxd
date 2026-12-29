use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::{
    CompilationInput, ResourceCapture, Stage, TextureKey, TextureState, TransformFeedback,
    spirv::{GraphicsProgram, compile_graphics},
};
use rspirv::spirv::{Dim, ImageFormat};

/// TXQ of the texture width into R0, on the same handle as [`tex`].
const SIZE_QUERY: u64 = (0x37d2 << 50) | (1 << 22) | (1 << 31) | (255 << 8);

/// TEX of four components into R4 with the encoded shape.
fn tex(encoded_shape: u64) -> u64 {
    (0x3000u64 << 50)
        | (1 << 55)
        | (encoded_shape << 28)
        | (1 << 31)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4
}

/// A vertex stage and a fragment stage running `code` that writes R0 to the
/// first component of color target 0, so a queried size reaches the output.
fn group(code: &[u64], fragment_resources: ResourceCapture) -> CompilationInput {
    let code: Vec<_> = code.iter().copied().chain([capture::EXIT]).collect();
    capture::group(
        system::host(32),
        capture::stage(Stage::Vertex, &[capture::EXIT], capture::state(), 0, 0),
        capture::stage_with_resources(
            Stage::Fragment,
            &code,
            capture::state(),
            1,
            0,
            fragment_resources,
        ),
    )
}

/// A draw's resources with the texture bound as `dimension` and `array`.
fn bound(key: TextureKey, dimension: Dim, array: bool) -> ResourceCapture {
    let state = TextureState {
        dimension,
        array,
        multisample: false,
        shadow: false,
        format: ImageFormat::Rgba8,
        normalized_coordinates: true,
    };
    ResourceCapture::capture(
        1,
        false,
        &[Some(65_536); 18],
        1,
        1,
        &[(key, state)],
        TransformFeedback::Disabled,
    )
    .unwrap()
}

fn fragment_words(program: &GraphicsProgram) -> Vec<u32> {
    program
        .stages()
        .iter()
        .find(|shader| shader.stage() == Stage::Fragment)
        .unwrap()
        .words()
        .to_vec()
}

/// A program prepared with the static texture guess serves draws that bind
/// the texture with the shape its instruction states, and its SPIR-V is the
/// translation those draws would otherwise get. One case differs from the
/// guess in dimension, the other in array layout.
#[test]
fn prepared_textures_take_the_instruction_shape() {
    for (encoded, dimension, array) in [(6, Dim::DimCube, false), (3, Dim::Dim2D, true)] {
        let prepared = group(&[tex(encoded)], ResourceCapture::static_prewarm(false));
        let program = compile_graphics(&prepared).unwrap();
        let [descriptor] = program.stages()[1].metadata().textures.as_slice() else {
            panic!("one texture expected");
        };
        // No query uses the texture, so no array variant is needed.
        assert!(!descriptor.usage.texture_query);
        let specialization = prepared
            .specialization_only(&program)
            .successful_specialization(&program)
            .unwrap();

        let draw =
            |dimension, array| group(&[tex(encoded)], bound(descriptor.key, dimension, array));
        assert!(specialization.matches(&draw(dimension, array)));
        assert_eq!(
            fragment_words(&program),
            fragment_words(&compile_graphics(&draw(dimension, array)).unwrap())
        );
        assert!(!specialization.matches(&draw(Dim::Dim3D, array)));
        assert!(!specialization.matches(&draw(dimension, !array)));
    }
}

/// A size query keeps the prepared capture's guessed shape when another
/// view of the same handle takes its shape from a sampling instruction.
#[test]
fn prepared_queried_textures_keep_the_guess() {
    for code in [[tex(6), SIZE_QUERY], [SIZE_QUERY, tex(6)]] {
        let prepared = group(&code, ResourceCapture::static_prewarm(false));
        let program = compile_graphics(&prepared).unwrap();
        let descriptor = program.stages()[1]
            .metadata()
            .textures
            .iter()
            .find(|descriptor| descriptor.usage.texture_query)
            .unwrap();
        let specialization = prepared
            .specialization_only(&program)
            .successful_specialization(&program)
            .unwrap();

        let cube = group(&code, bound(descriptor.key, Dim::DimCube, false));
        assert_ne!(
            fragment_words(&program),
            fragment_words(&compile_graphics(&cube).unwrap())
        );
        assert!(!specialization.matches(&cube));
    }
}
