//! Per-process resource counters from macOS `proc_pid_rusage`, flavor `rusage_info_v6`.
//!
//! Instructions and cycles retired do not move with clock speed or with other programs
//! sharing the machine, so they are the steadiest reading of how much work a frame costs.
//! Other platforms return `None`.

/// A reading of this process's counters; they only grow, except the footprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Usage {
    /// Instructions retired on every core (`ri_instructions`).
    pub instructions: u64,
    /// CPU cycles on every core (`ri_cycles`).
    pub cycles: u64,
    /// Physical footprint now, in bytes (`ri_phys_footprint`): what the process is charged for.
    pub footprint_bytes: u64,
    /// CPU energy billed to the process, in joules (`ri_energy_nj`).
    pub energy_j: f64,
}

/// Word positions in `struct rusage_info_v6` (macOS SDK <sys/resource.h>) after the 16-byte
/// uuid, counting 8-byte fields up to `ri_pcycles`. The libc crate stops at v4, which has no
/// energy counter that is filled on Apple silicon.
mod field {
    pub const PHYS_FOOTPRINT: usize = 7;
    pub const INSTRUCTIONS: usize = 29;
    pub const CYCLES: usize = 30;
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
    const RUSAGE_INFO_V6: libc::c_int = 6;
    let mut info: RusageInfoV6 = unsafe { std::mem::zeroed() };
    // SAFETY: the kernel writes at most size_of::<RusageInfoV6>() bytes for flavor 6.
    let rc = unsafe { libc::proc_pid_rusage(libc::getpid(), RUSAGE_INFO_V6, (&mut info as *mut RusageInfoV6).cast()) };
    (rc == 0).then(|| Usage {
        instructions: info.before[field::INSTRUCTIONS],
        cycles: info.before[field::CYCLES],
        footprint_bytes: info.before[field::PHYS_FOOTPRINT],
        energy_j: info.energy_nj as f64 / 1e9,
    })
}

#[cfg(not(target_os = "macos"))]
pub fn read() -> Option<Usage> {
    None
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// Intent: the bench reports instructions, cycles and memory growth per run, so each
    /// reading must follow real work of the matching size.
    #[test]
    fn counters_follow_real_work_and_memory() {
        let a = read().expect("proc_pid_rusage answers for this process");
        let mut acc = 0u64;
        for i in 0..200_000_000u64 {
            acc = std::hint::black_box(acc.wrapping_mul(31).wrapping_add(i));
        }
        std::hint::black_box(acc);
        let mut block = vec![0u8; 256 << 20];
        for page in block.chunks_mut(4096) {
            page[0] = 1;
        }
        let b = read().unwrap();
        std::hint::black_box(&block);

        // The loop is at least three instructions per iteration.
        let instr = b.instructions - a.instructions;
        assert!(instr >= 600_000_000, "instructions grew by only {instr}");
        // A dependent multiply-add chain retires about one instruction per cycle or fewer.
        let cycles = b.cycles - a.cycles;
        assert!(cycles >= instr / 8 && cycles <= instr * 8, "cycles grew by {cycles} for {instr} instructions");
        let grown = b.footprint_bytes.saturating_sub(a.footprint_bytes);
        assert!(grown >= 200 << 20, "footprint grew by only {grown} bytes after touching 256 MiB");
        assert!(b.energy_j >= a.energy_j);
    }
}
