use super::{TitleViewport, cover_voids};
use ash::vk;

fn extent() -> vk::Extent2D {
    vk::Extent2D {
        width: 3840,
        height: 2160,
    }
}

fn viewport(x: f32, y: f32, width: f32, height: f32) -> Option<TitleViewport> {
    Some(TitleViewport {
        x,
        y,
        width,
        height,
        min_depth: 0.0,
        max_depth: 1.0,
    })
}

/// `voids` is the one judgement that can invalidate a coverage reading, so it is pinned
/// here: a full-extent and an in-bounds rect do not void it, an empty rect, an off-target
/// rect and a rect entirely above or left of the target do, and a list that set no viewport
/// is `n-a` -- unsupported, never a pass.
#[test]
fn a_viewport_that_encloses_no_pixels_voids_the_reading() {
    assert_eq!(cover_voids(None, extent()), "n-a");
    assert_eq!(cover_voids(viewport(0.0, 0.0, 3840.0, 2160.0), extent()), "no");
    assert_eq!(cover_voids(viewport(100.0, 50.0, 640.0, 360.0), extent()), "no");
    assert_eq!(cover_voids(viewport(0.0, 0.0, 0.0, 100.0), extent()), "yes");
    assert_eq!(cover_voids(viewport(0.0, 0.0, 100.0, 0.0), extent()), "yes");
    assert_eq!(cover_voids(viewport(5000.0, 0.0, 100.0, 100.0), extent()), "yes");
    assert_eq!(cover_voids(viewport(0.0, -200.0, 100.0, 100.0), extent()), "yes");
    assert_eq!(cover_voids(viewport(-400.0, 0.0, 100.0, 100.0), extent()), "yes");
}
