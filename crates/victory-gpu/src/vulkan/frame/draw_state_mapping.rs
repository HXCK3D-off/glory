use super::{
    RecordedState, TitleRect, TitleViewport, console_topology, topology_class, topology_used,
    vulkan_scissor,
};
use ash::vk;

fn extent() -> vk::Extent2D {
    vk::Extent2D {
        width: 3840,
        height: 2160,
    }
}

/// The full-extent viewport this host has always used, written out: the flip is one
/// negative height with the origin on the rect's bottom edge, and a title's rect takes
/// the same shape so the two are the same geometry, not two conventions.
#[test]
fn a_title_viewport_is_flipped_the_way_the_full_extent_is() {
    let full = TitleViewport {
        x: 0.0,
        y: 0.0,
        width: 3840.0,
        height: 2160.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }
    .vulkan();
    assert_eq!(full.x, 0.0);
    assert_eq!(full.y, 2160.0);
    assert_eq!(full.width, 3840.0);
    assert_eq!(full.height, -2160.0);

    // A sub-rect keeps its own origin and size, moved to its bottom edge.
    let small = TitleViewport {
        x: 100.0,
        y: 50.0,
        width: 640.0,
        height: 360.0,
        min_depth: 0.5,
        max_depth: 1.0,
    }
    .vulkan();
    assert_eq!((small.x, small.y, small.width, small.height), (100.0, 410.0, 640.0, -360.0));
    assert_eq!((small.min_depth, small.max_depth), (0.5, 1.0));

    // A negative height the title wrote itself is preserved rather than clamped.
    let flipped = TitleViewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: -50.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }
    .vulkan();
    assert_eq!((flipped.y, flipped.height), (-50.0, 50.0));
}

/// A scissor is clamped into the target: Vulkan refuses an inverted rect, and an empty
/// one is a draw that paints nothing, so neither may be produced from a title's garbage.
#[test]
fn a_scissor_is_clamped_to_the_target() {
    let inside: TitleRect = (100, 50, 300, 200);
    let rect = vulkan_scissor(inside, extent());
    assert_eq!((rect.offset.x, rect.offset.y), (100, 50));
    assert_eq!((rect.extent.width, rect.extent.height), (200, 150));

    let oversized: TitleRect = (-10, -10, 4000, 3000);
    let rect = vulkan_scissor(oversized, extent());
    assert_eq!((rect.offset.x, rect.offset.y), (0, 0));
    assert_eq!((rect.extent.width, rect.extent.height), (3840, 2160));

    let inverted: TitleRect = (300, 200, 100, 50);
    let rect = vulkan_scissor(inverted, extent());
    assert_eq!((rect.offset.x, rect.offset.y), (300, 200));
    assert_eq!((rect.extent.width, rect.extent.height), (0, 0));
}

/// The console's numbering as a Vulkan topology. Adjacency is 10..13, patch lists are
/// 33..64 and need stages this host does not build, and everything else -- including the
/// 17 this title was seen passing at boot -- is refused rather than mapped to a guess.
#[test]
fn the_topology_table_names_the_forms_it_draws() {
    assert_eq!(console_topology(1), Some(vk::PrimitiveTopology::POINT_LIST));
    assert_eq!(console_topology(4), Some(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert_eq!(console_topology(5), Some(vk::PrimitiveTopology::TRIANGLE_STRIP));
    assert_eq!(
        console_topology(13),
        Some(vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY)
    );
    assert_eq!(console_topology(0), None);
    assert_eq!(console_topology(17), None);
    assert_eq!(console_topology(33), None);
}

/// A recorded topology may replace the pipeline's form only inside the class the
/// pipeline declared; the switch off is the behaviour of every build before this one.
#[test]
fn a_topology_outside_the_declared_class_is_refused() {
    assert_eq!(
        topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(5), true),
        vk::PrimitiveTopology::TRIANGLE_STRIP
    );
    assert_eq!(
        topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(2), true),
        vk::PrimitiveTopology::TRIANGLE_LIST
    );
    assert_eq!(
        topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(17), true),
        vk::PrimitiveTopology::TRIANGLE_LIST
    );
    assert_eq!(
        topology_used(vk::PrimitiveTopology::TRIANGLE_LIST, Some(5), false),
        vk::PrimitiveTopology::TRIANGLE_LIST
    );
    assert_eq!(topology_class(vk::PrimitiveTopology::TRIANGLE_STRIP), 2);
    assert_eq!(topology_class(vk::PrimitiveTopology::LINE_STRIP), 1);
}

/// The whole A/B in one test: a recorded viewport and scissor reach the pair the draw is
/// issued with, and the switch off is byte-for-byte the pair this host used before.
#[test]
fn the_recorded_viewport_reaches_the_drawn_state() {
    let recorded = RecordedState {
        topology: Some(4),
        viewports: vec![TitleViewport {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
        scissors: vec![(0, 0, 1920, 1080)],
    };
    let (viewport, scissor) = recorded.applied(extent(), true);
    assert_eq!(
        (viewport.x, viewport.y, viewport.width, viewport.height),
        (0.0, 1080.0, 1920.0, -1080.0)
    );
    assert_eq!((scissor.extent.width, scissor.extent.height), (1920, 1080));

    let (off_viewport, off_scissor) = recorded.applied(extent(), false);
    assert_eq!(
        (
            off_viewport.x,
            off_viewport.y,
            off_viewport.width,
            off_viewport.height
        ),
        (0.0, 2160.0, 3840.0, -2160.0)
    );
    assert_eq!((off_scissor.extent.width, off_scissor.extent.height), (3840, 2160));

    // A list that set nothing is the full extent even with the switch on.
    let empty = RecordedState::default();
    let (same_viewport, same_scissor) = empty.applied(extent(), true);
    assert_eq!((same_viewport.width, same_viewport.height), (3840.0, -2160.0));
    assert_eq!((same_scissor.extent.width, same_scissor.extent.height), (3840, 2160));
}
