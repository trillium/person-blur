//! Per-process resource counters.
//!
//! macOS: `proc_pid_rusage`, flavor `rusage_info_v6`. Instructions retired do not move with clock
//! speed, and other programs sharing the machine add at most 1.0% to them, so they are the steadiest
//! reading of how much work a frame costs. Cycles over CPU time is the clock the process was given.
//!
//! Linux: resident memory from `/proc/self/statm`. Most virtual machines give a process no
//! hardware instruction counter (no PMU is passed through, and Ubuntu's `perf_event_paranoid` of
//! 4 refuses `perf_event_open` anyway), so there instructions come from a run under valgrind's
//! callgrind, which the bench starts and steers through [`valgrind`].
//!
//! Peak resident memory comes from `getrusage` on both. Other platforms return `None`.

/// A reading of this process's counters; they only grow, except the footprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Usage {
    /// Instructions retired on every core (`ri_instructions`); macOS on a real Mac only.
    pub instructions: Option<u64>,
    /// CPU cycles on every core (`ri_cycles`); macOS on a real Mac only.
    pub cycles: Option<u64>,
    /// Memory the process is charged for now, in bytes: the physical footprint on macOS
    /// (`ri_phys_footprint`), resident memory on Linux.
    pub footprint_bytes: u64,
    /// Highest resident memory since the process started, in bytes (`ru_maxrss`).
    pub peak_bytes: u64,
    /// CPU energy billed to the process, in joules (`ri_energy_nj`); macOS only.
    pub energy_j: Option<f64>,
    /// CPU cycles on performance cores (`ri_pcycles`); macOS on a real Mac only.
    pub pcycles: Option<u64>,
    /// Milliseconds the process's threads were runnable, running or waiting for a core
    /// (`ri_runnable_time`); macOS only. The kernel counts it in a few milliseconds' steps.
    pub runnable_ms: Option<f64>,
    /// Milliseconds the process ran on a CPU, user and system (`ri_user_time` + `ri_system_time`);
    /// macOS only.
    pub cpu_ms: Option<f64>,
}

/// `ru_maxrss`: bytes on macOS, KiB on Linux.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn peak_resident_bytes() -> u64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: getrusage only writes into the struct we pass.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let max = usage.ru_maxrss.max(0) as u64;
    if cfg!(target_os = "macos") {
        max
    } else {
        max * 1024
    }
}

/// Word positions in `struct rusage_info_v6` (macOS SDK <sys/resource.h>) after the 16-byte
/// uuid, counting 8-byte fields up to `ri_pcycles`. The libc crate stops at v4, which has no
/// energy counter that is filled on Apple silicon.
#[cfg(target_os = "macos")]
mod field {
    pub const USER_TIME: usize = 0;
    pub const SYSTEM_TIME: usize = 1;
    pub const PHYS_FOOTPRINT: usize = 7;
    pub const INSTRUCTIONS: usize = 29;
    pub const CYCLES: usize = 30;
    pub const RUNNABLE_TIME: usize = 34;
    pub const PCYCLES: usize = 39;
}

/// Milliseconds in one mach absolute-time unit: the time fields of `rusage_info_v6` count in them,
/// and on Apple silicon a unit is 125/3 ns, not 1 ns.
#[cfg(target_os = "macos")]
#[allow(deprecated)] // the libc crate points to mach2, which this crate does not otherwise need
fn mach_unit_ms() -> Option<f64> {
    let mut base = libc::mach_timebase_info { numer: 0, denom: 0 };
    // SAFETY: mach_timebase_info only writes into the struct we pass.
    let rc = unsafe { libc::mach_timebase_info(&mut base) };
    (rc == 0 && base.denom != 0).then(|| base.numer as f64 / base.denom as f64 / 1e6)
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct RusageInfoV6 {
    uuid: [u8; 16],
    /// `ri_user_time` through `ri_pcycles`.
    before: [u64; 40],
    energy_nj: u64,
    /// `ri_penergy_nj` through `ri_reserved[9]`.
    after: [u64; 15],
}

#[cfg(target_os = "macos")]
const _: () = assert!(std::mem::size_of::<RusageInfoV6>() == 464);

#[cfg(target_os = "macos")]
pub fn read() -> Option<Usage> {
    // A macOS virtual machine has no such counters and reports 0.
    let counter = |count: u64| (count > 0).then_some(count);
    const RUSAGE_INFO_V6: libc::c_int = 6;
    let mut info: RusageInfoV6 = unsafe { std::mem::zeroed() };
    // SAFETY: the kernel writes at most size_of::<RusageInfoV6>() bytes for flavor 6.
    let rc = unsafe { libc::proc_pid_rusage(libc::getpid(), RUSAGE_INFO_V6, (&mut info as *mut RusageInfoV6).cast()) };
    let unit = mach_unit_ms();
    let ms = |units: u64| unit.map(|u| units as f64 * u);
    (rc == 0).then(|| Usage {
        pcycles: counter(info.before[field::PCYCLES]),
        runnable_ms: ms(info.before[field::RUNNABLE_TIME]),
        cpu_ms: ms(info.before[field::USER_TIME] + info.before[field::SYSTEM_TIME]),
        instructions: counter(info.before[field::INSTRUCTIONS]),
        cycles: counter(info.before[field::CYCLES]),
        footprint_bytes: info.before[field::PHYS_FOOTPRINT],
        peak_bytes: peak_resident_bytes(),
        energy_j: Some(info.energy_nj as f64 / 1e9),
    })
}

/// The system's heat level, from the notify key `com.apple.system.thermalpressurelevel`: 0 is
/// normal, and a higher number is the system asking programs to do less. Needs no administrator
/// rights. `None` off macOS or when the key cannot be read.
#[cfg(target_os = "macos")]
pub fn thermal_level() -> Option<u32> {
    use std::ffi::c_char;
    extern "C" {
        fn notify_register_check(name: *const c_char, token: *mut libc::c_int) -> u32;
        fn notify_get_state(token: libc::c_int, state: *mut u64) -> u32;
        fn notify_cancel(token: libc::c_int) -> u32;
    }
    const NOTIFY_STATUS_OK: u32 = 0;
    let mut token: libc::c_int = 0;
    let mut state: u64 = 0;
    // SAFETY: the name is a NUL-terminated string and both out-pointers are valid for writes.
    let level = unsafe {
        let key = c"com.apple.system.thermalpressurelevel";
        if notify_register_check(key.as_ptr(), &mut token) != NOTIFY_STATUS_OK {
            return None;
        }
        let ok = notify_get_state(token, &mut state) == NOTIFY_STATUS_OK;
        notify_cancel(token);
        ok.then_some(state as u32)
    };
    level
}

#[cfg(not(target_os = "macos"))]
pub fn thermal_level() -> Option<u32> {
    None
}

#[cfg(target_os = "linux")]
pub fn read() -> Option<Usage> {
    // statm: total program size, then resident pages.
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    Some(Usage {
        instructions: None,
        cycles: None,
        footprint_bytes: resident * page.max(0) as u64,
        peak_bytes: peak_resident_bytes(),
        energy_j: None,
        pcycles: None,
        runnable_ms: None,
        cpu_ms: None,
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn read() -> Option<Usage> {
    None
}

/// Client requests to valgrind (valgrind.h and callgrind.h, Valgrind 3.22). Outside valgrind the
/// request sequence is a few register rotations that sum to a full turn, so it changes nothing
/// and every request returns its default.
pub mod valgrind {
    const RUNNING_ON_VALGRIND: u64 = 0x1001;
    /// `VG_USERREQ_TOOL_BASE('C','T')`; callgrind's requests count up from it.
    const CALLGRIND_BASE: u64 = (b'C' as u64) << 24 | (b'T' as u64) << 16;
    const CALLGRIND_START_INSTRUMENTATION: u64 = CALLGRIND_BASE + 4;
    const CALLGRIND_STOP_INSTRUMENTATION: u64 = CALLGRIND_BASE + 5;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn request(code: u64, default: u64) -> u64 {
        let args: [u64; 6] = [code, 0, 0, 0, 0, 0];
        let mut result = default;
        // SAFETY: valgrind's amd64 sequence: four rotations of rdi by 128 bits in all, then
        // `xchg rbx, rbx`, which leaves rbx as it was. Valgrind reads the arguments at rax and
        // writes the answer to rdx; natively rdx keeps the default.
        unsafe {
            std::arch::asm!(
                "rol rdi, 3", "rol rdi, 13", "rol rdi, 61", "rol rdi, 51",
                "xchg rbx, rbx",
                in("rax") args.as_ptr(),
                inout("rdx") result,
                out("rdi") _,
                options(nostack),
            );
        }
        result
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn request(code: u64, default: u64) -> u64 {
        let args: [u64; 6] = [code, 0, 0, 0, 0, 0];
        let mut result = default;
        // SAFETY: valgrind's arm64 sequence: four rotations of x12 by 128 bits in all, then
        // `orr x10, x10, x10`, which leaves x10 as it was. Valgrind reads the arguments at x4 and
        // writes the answer to x3; natively x3 keeps the default.
        unsafe {
            std::arch::asm!(
                "ror x12, x12, #3", "ror x12, x12, #13", "ror x12, x12, #51", "ror x12, x12, #61",
                "orr x10, x10, x10",
                in("x4") args.as_ptr(),
                inout("x3") result,
                out("x12") _,
                options(nostack),
            );
        }
        result
    }

    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    fn request(_code: u64, default: u64) -> u64 {
        default
    }

    /// Whether this process runs under valgrind (any tool).
    pub fn running() -> bool {
        request(RUNNING_ON_VALGRIND, 0) != 0
    }

    /// Under callgrind started with `--instr-atstart=no`, counts from here on every thread.
    pub fn start_counting() {
        request(CALLGRIND_START_INSTRUMENTATION, 0);
    }

    /// Stops what [`start_counting`] started.
    pub fn stop_counting() {
        request(CALLGRIND_STOP_INSTRUMENTATION, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Touches `mib` MiB page by page, so every page becomes resident.
    fn touch(mib: usize) -> Vec<u8> {
        let mut block = vec![0u8; mib << 20];
        for page in block.chunks_mut(4096) {
            page[0] = 1;
        }
        block
    }

    /// Intent: the bench reports instructions, cycles and memory growth per run, so each
    /// reading must follow real work of the matching size.
    #[cfg(target_os = "macos")]
    #[test]
    fn counters_follow_real_work_and_memory() {
        let a = read().expect("proc_pid_rusage answers for this process");
        let mut acc = 0u64;
        for i in 0..200_000_000u64 {
            acc = std::hint::black_box(acc.wrapping_mul(31).wrapping_add(i));
        }
        std::hint::black_box(acc);
        let block = touch(256);
        let b = read().unwrap();
        std::hint::black_box(&block);

        // The loop is at least three instructions per iteration.
        let instr = b.instructions.unwrap() - a.instructions.unwrap();
        assert!(instr >= 600_000_000, "instructions grew by only {instr}");
        // A dependent multiply-add chain retires about one instruction per cycle or fewer.
        let cycles = b.cycles.unwrap() - a.cycles.unwrap();
        assert!(cycles >= instr / 8 && cycles <= instr * 8, "cycles grew by {cycles} for {instr} instructions");
        let grown = b.footprint_bytes.saturating_sub(a.footprint_bytes);
        assert!(grown >= 200 << 20, "footprint grew by only {grown} bytes after touching 256 MiB");
        assert!(b.energy_j.unwrap() >= a.energy_j.unwrap());
    }

    /// Spins `threads` threads for `seconds` and returns the process's readings before and after.
    #[cfg(target_os = "macos")]
    fn spin(threads: usize, seconds: f64) -> (Usage, Usage) {
        let a = read().unwrap();
        let end = std::time::Instant::now() + std::time::Duration::from_secs_f64(seconds);
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                std::thread::spawn(move || {
                    let mut acc = 1u64;
                    while std::time::Instant::now() < end {
                        for i in 0..10_000u64 {
                            acc = std::hint::black_box(acc.wrapping_mul(31).wrapping_add(i));
                        }
                    }
                    acc
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        (a, read().unwrap())
    }

    /// Intent: a run is marked disturbed when it waited for a core, so the wait must grow when threads
    /// outnumber cores, and the time units that the 0.5 ms limit rests on must be right. Nothing here
    /// bounds what a busy Mac does to the lone thread, so load cannot fail it.
    #[cfg(target_os = "macos")]
    #[test]
    fn waiting_follows_oversubscription_and_times_are_in_milliseconds() {
        let cores = std::thread::available_parallelism().unwrap().get();
        let rusage_cpu_ms = || {
            let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
            // SAFETY: getrusage only writes into the struct we pass.
            unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
            let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
            tv(usage.ru_utime) + tv(usage.ru_stime)
        };
        let before = rusage_cpu_ms();
        let (a, b) = spin(1, 1.5);
        let kernel_ms = rusage_cpu_ms() - before;
        let counted_ms = b.cpu_ms.unwrap() - a.cpu_ms.unwrap();
        // getrusage counts in microseconds, the mach unit is 125/3 ns: an unconverted count is 40 times off.
        assert!((counted_ms - kernel_ms).abs() < 0.1 * kernel_ms + 100.0, "{counted_ms} ms counted, {kernel_ms} ms by getrusage");
        // The thread was runnable for the whole spin, whatever else the Mac was doing.
        let runnable_ms = b.runnable_ms.unwrap() - a.runnable_ms.unwrap();
        assert!(runnable_ms >= 1400.0, "runnable for only {runnable_ms} ms of a 1500 ms spin");

        let (a, b) = spin(cores * 3, 1.5);
        let runnable = b.runnable_ms.unwrap() - a.runnable_ms.unwrap();
        let waited = runnable - (b.cpu_ms.unwrap() - a.cpu_ms.unwrap());
        // Three threads for every core: at most a third of each thread's time can be on a core.
        assert!(waited / runnable > 0.5, "the crowd waited only {waited} of {runnable} ms");
        let p = (b.pcycles.unwrap() - a.pcycles.unwrap()) as f64 / (b.cycles.unwrap() - a.cycles.unwrap()) as f64;
        assert!((0.0..=1.0).contains(&p), "performance-core share {p}");
    }

    /// Intent: the bench reads the heat level before and after each run; 0 is normal on a cool Mac.
    #[cfg(target_os = "macos")]
    #[test]
    fn heat_level_is_readable() {
        assert!(thermal_level().is_some_and(|level| level < 4), "{:?}", thermal_level());
    }

    /// Intent: the bench reports memory growth and peak memory on Linux, so
    /// both must follow memory the process really touched.
    #[cfg(target_os = "linux")]
    #[test]
    fn resident_and_peak_memory_follow_touched_memory() {
        let a = read().expect("/proc/self/statm answers for this process");
        let block = touch(256);
        let b = read().unwrap();
        std::hint::black_box(&block);
        let grown = b.footprint_bytes.saturating_sub(a.footprint_bytes);
        assert!(grown >= 200 << 20, "resident memory grew by only {grown} bytes after touching 256 MiB");
        // The kernel keeps both readings in per-CPU batches, so the peak can trail the resident
        // reading taken a moment earlier by a few hundred KiB; compare against what was touched.
        let high = a.footprint_bytes + (200 << 20);
        assert!(b.peak_bytes >= high, "peak {} below resident before plus 200 MiB, {high}", b.peak_bytes);
        drop(block);
        let c = read().unwrap();
        assert!(c.peak_bytes >= high, "peak {} fell below the high-water mark {high} after freeing", c.peak_bytes);
        assert_eq!((c.instructions, c.cycles, c.energy_j), (None, None, None));
    }

    /// Intent: the bench sends these requests on every machine, so outside
    /// valgrind they must do nothing and answer "not under valgrind".
    #[test]
    fn valgrind_requests_do_nothing_outside_valgrind() {
        valgrind::start_counting();
        valgrind::stop_counting();
        assert!(!valgrind::running());
    }
}
