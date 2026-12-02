//! The number of threads, once given at the start.

use fsb_engine::lanes::{self, Lane};

#[test]
fn the_number_given_is_the_cores_and_every_lane_s_size() {
    lanes::init(Some(3));
    lanes::init(Some(7));
    assert_eq!(lanes::cores(), 3);
    assert_eq!(lanes::limited(), Some(3));
    for lane in [Lane::Picture, Lane::Heavy, Lane::Idle] {
        assert_eq!(lanes::threads(lane), 3);
        assert_eq!(lanes::install(lane, rayon::current_num_threads), 3);
    }
    assert_eq!(rayon::current_num_threads(), 3);
}
