//! One module a tool, each with a main run by name from the program's first argument.

pub mod all_tags;
pub mod background_check;
pub mod big_image_check;
pub mod columns_check;
pub mod dm_stack_cal;
pub mod draw_speed;
pub mod element_map_check;
pub mod export_check;
pub mod fft_edges;
pub mod fft_speed;
pub mod fourd_check;
pub mod fourd_full_check;
pub mod fourd_mask_check;
pub mod fourd_reduce_check;
pub mod fourd_ui_costs;
pub mod gpa_check;
pub mod gpu_compare;
pub mod gpu_speed;
pub mod info;
pub mod lattice_check;
pub mod lattice_search_check;
pub mod layers_bench;
pub mod layers_dump;
pub mod mains_eval;
pub mod meta_scan;
pub mod packed_check;
pub mod parallax_check;
pub mod pca_tool;
pub mod read_speed_check;
pub mod roundtrip;
pub mod scanline_eval;
pub mod spectrum_check;
pub mod spectrum_files_check;
pub mod ssb_check;
pub mod upsample_check;
pub mod zero_loss_check;

/// Every tool, by the name given on the command line.
pub const ALL: &[(&str, fn())] = &[
    ("all_tags", all_tags::main),
    ("background_check", background_check::main),
    ("big_image_check", big_image_check::main),
    ("columns_check", columns_check::main),
    ("dm_stack_cal", dm_stack_cal::main),
    ("draw_speed", draw_speed::main),
    ("element_map_check", element_map_check::main),
    ("export_check", export_check::main),
    ("fft_edges", fft_edges::main),
    ("fft_speed", fft_speed::main),
    ("fourd_check", fourd_check::main),
    ("fourd_full_check", fourd_full_check::main),
    ("fourd_mask_check", fourd_mask_check::main),
    ("fourd_reduce_check", fourd_reduce_check::main),
    ("fourd_ui_costs", fourd_ui_costs::main),
    ("gpa_check", gpa_check::main),
    ("gpu_compare", gpu_compare::main),
    ("gpu_speed", gpu_speed::main),
    ("info", info::main),
    ("lattice_check", lattice_check::main),
    ("lattice_search_check", lattice_search_check::main),
    ("layers_bench", layers_bench::main),
    ("layers_dump", layers_dump::main),
    ("mains_eval", mains_eval::main),
    ("meta_scan", meta_scan::main),
    ("packed_check", packed_check::main),
    ("pca_tool", pca_tool::main),
    ("read_speed_check", read_speed_check::main),
    ("roundtrip", roundtrip::main),
    ("scanline_eval", scanline_eval::main),
    ("spectrum_check", spectrum_check::main),
    ("spectrum_files_check", spectrum_files_check::main),
    ("parallax_check", parallax_check::main),
    ("ssb_check", ssb_check::main),
    ("upsample_check", upsample_check::main),
    ("zero_loss_check", zero_loss_check::main),
];
