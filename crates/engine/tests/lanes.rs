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
    // Where the system allows, the whole program is held to them: this thread and the ones it starts.
    let machine = std::thread::available_parallelism().map_or(4, |n| n.get());
    if cfg!(any(windows, target_os = "linux")) && machine > 3 && machine <= 64 {
        assert!(lanes::confined());
        assert_eq!(allowed(), Some(3));
        assert_eq!(std::thread::spawn(allowed).join().unwrap(), Some(3));
        assert_eq!(lanes::using(), Some(format!("Using 3 of {machine} threads")));
    }
}

/// How many of the processor's threads this program may run on, where the system says.
fn allowed() -> Option<usize> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
        let (mut process, mut system) = (0usize, 0usize);
        // SAFETY: the current process's own handle and two numbers to fill in.
        let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) };
        return (ok != 0).then(|| process.count_ones() as usize);
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a zeroed set, filled in for the calling thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                return None;
            }
            return Some((0..libc::CPU_SETSIZE as usize).filter(|i| libc::CPU_ISSET(*i, &set)).count());
        }
    }
    #[allow(unreachable_code)]
    None
}
