//! The host's NUMA topology as sysfs gives it: its nodes and the CPUs of each this process may run
//! on, by physical core, the node of each TPU PCI function, and its network interfaces, of which
//! its data NICs. Beside it: pinning a thread to a node's CPUs, and reading back the node pages of
//! memory are on.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::Error;

/// Google's PCI vendor id, which the hosts' TPU functions carry.
const GOOGLE_VENDOR: &str = "0x1ae0";
/// The driver a TPU function is bound to: libtpu opens the chips through `/dev/vfio`.
const TPU_DRIVER: &str = "vfio-pci";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    /// The node's CPUs this process may run on.
    pub cpus: Vec<usize>,
    /// The same CPUs by physical core: each core's CPUs (its hyperthreads) in order, the cores in
    /// order of their first CPU. A CPU sysfs gives no core of is a core of its own.
    pub cores: Vec<Vec<usize>>,
}

impl Node {
    /// The CPUs each of `workers` threads of the node is pinned to, in order: the node's first
    /// `workers` cores, a core each, so that no two workers share a core. A worker takes both
    /// hyperthreads of its core, which no other worker runs on, so that the kernel can move it
    /// off one another thread runs on. Where the node has fewer cores than `workers`, every
    /// worker is pinned to all the node's CPUs.
    pub fn worker_cpus(&self, workers: usize) -> Vec<Vec<usize>> {
        if self.cores.len() < workers {
            return vec![self.cpus.clone(); workers];
        }
        self.cores[..workers].to_vec()
    }

    /// The node's CPUs on cores that none of `workers` threads ([`Self::worker_cpus`]) is
    /// pinned to, in order: none where the workers are pinned to all the node's CPUs.
    pub fn worker_free_cpus(&self, workers: usize) -> Vec<usize> {
        if self.cores.len() < workers {
            return Vec::new();
        }
        let mut cpus = self.cores[workers..].concat();
        cpus.sort_unstable();
        cpus
    }
}

/// A TPU PCI function: a function of Google's vendor id bound to `vfio-pci`. The rule names no
/// device id, so it holds for every generation whose chips libtpu opens through vfio (v5p's are
/// 0x0062). Google's other functions on a TPU host are bound to drivers of their own and are not
/// TPUs: v5p's gVNIC (0x0042, `gve`) and NVMe disk (0x001f, `nvme`) sit on node 0, where the 4 TPUs
/// sit 2 on each node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    pub pci: String,
    /// `None` where the function reports no node.
    pub node: Option<u32>,
}

/// What a network interface is, by its sysfs entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NicKind {
    /// On a bus device: a PCI function, or a virtio device of one.
    Physical,
    /// Of no device and on no other interface, such as a tunnel.
    #[default]
    Virtual,
    /// Of no device, its link another interface (`iflink`) and of no `DEVTYPE`: a veth, whose
    /// link is its peer. A pod's `eth0` is one, its peer in the host's network.
    Veth,
    Bridge,
    Loopback,
}

/// A network interface, as sysfs and `getifaddrs` give it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nic {
    pub name: String,
    pub kind: NicKind,
    /// The PCI function the interface is on, if any.
    pub pci: Option<String>,
    /// The driver of the interface's device, if it has one.
    pub driver: Option<String>,
    /// The speed the interface reports, in Mb/s: a physical one's is its link's; a virtual
    /// one's is its driver's nominal speed (a veth's is 10000), no link's.
    pub speed_mbps: Option<u64>,
    pub mtu: Option<u32>,
    /// The NUMA node of its device, or of the PCI function the device is on.
    pub node: Option<u32>,
    pub addrs: Vec<IpAddr>,
    pub rx_queues: usize,
    pub tx_queues: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    nodes: Vec<Node>,
    devices: Vec<Device>,
    interfaces: Vec<Nic>,
    /// The indices of the data NICs in `interfaces`.
    data: Vec<usize>,
}

/// The `type` of a loopback interface (ARPHRD_LOOPBACK).
const LOOPBACK_TYPE: i64 = 772;

/// The number a sysfs file holds.
fn number(path: &Path) -> Option<i64> {
    read(path)?.trim().parse().ok()
}

/// Whether `s` is a PCI address, `dddd:bb:dd.f`.
fn is_pci(s: &str) -> bool {
    let b = s.as_bytes();
    let hex = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_hexdigit);
    b.len() == 12
        && (b[4], b[7], b[10]) == (b':', b':', b'.')
        && hex(0..4)
        && hex(5..7)
        && hex(8..10)
        && hex(11..12)
}

/// The interface of the sysfs entry `dir` (`/sys/class/net/<name>`), and whether it is up: of
/// any operstate but `down`, as a loopback's `unknown`.
fn interface(sys: &Path, dir: &Path, name: String) -> (Nic, bool) {
    let device = std::fs::canonicalize(dir.join("device")).ok();
    // The PCI function is the device, or the device is on it: a virtio NIC is a virtio device
    // under its function.
    let pci = (device.iter())
        .flat_map(|d| d.ancestors())
        .filter_map(|a| a.file_name()?.to_str())
        .find(|s| is_pci(s))
        .map(str::to_string);
    let driver = std::fs::read_link(dir.join("device/driver"))
        .ok()
        .and_then(|d| Some(d.file_name()?.to_str()?.to_string()));
    let function_node = || {
        let p = pci.as_ref()?;
        number(&sys.join("bus/pci/devices").join(p).join("numa_node"))
    };
    let node = (number(&dir.join("device/numa_node")).or_else(function_node))
        .and_then(|n| u32::try_from(n).ok());
    let uevent = read(&dir.join("uevent")).unwrap_or_default();
    let kind = if number(&dir.join("type")) == Some(LOOPBACK_TYPE) {
        NicKind::Loopback
    } else if dir.join("bridge").is_dir() {
        NicKind::Bridge
    } else if device.is_some() {
        NicKind::Physical
    } else if number(&dir.join("iflink")) != number(&dir.join("ifindex"))
        && !uevent.contains("DEVTYPE=")
    {
        NicKind::Veth
    } else {
        NicKind::Virtual
    };
    let queues = |prefix: &str| {
        (std::fs::read_dir(dir.join("queues")).into_iter().flatten())
            .filter(|e| {
                (e.as_ref()).is_ok_and(|e| e.file_name().to_string_lossy().starts_with(prefix))
            })
            .count()
    };
    let nic = Nic {
        kind,
        pci,
        driver,
        speed_mbps: number(&dir.join("speed")).and_then(|s| u64::try_from(s).ok()),
        mtu: number(&dir.join("mtu")).and_then(|m| u32::try_from(m).ok()),
        node,
        addrs: Vec::new(),
        rx_queues: queues("rx-"),
        tx_queues: queues("tx-"),
        name,
    };
    let up = read(&dir.join("operstate")).is_none_or(|s| s.trim() != "down");
    (nic, up)
}

/// This process's interfaces' addresses, by interface name (`getifaddrs`).
fn if_addrs() -> Vec<(String, IpAddr)> {
    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills `head` with a list, freed below.
    let rc = unsafe { libc::getifaddrs(&mut head) };
    assert_eq!(rc, 0, "getifaddrs: {}", std::io::Error::last_os_error());
    let mut out = Vec::new();
    let mut at = head;
    while !at.is_null() {
        // SAFETY: an entry of the list, which lives until it is freed.
        let ifa = unsafe { &*at };
        at = ifa.ifa_next;
        if ifa.ifa_addr.is_null() {
            continue;
        }
        // SAFETY: a non-null address of the entry, of the family it names.
        let addr = unsafe {
            match i32::from((*ifa.ifa_addr).sa_family) {
                libc::AF_INET => {
                    let a = &*ifa.ifa_addr.cast::<libc::sockaddr_in>();
                    IpAddr::V4(Ipv4Addr::from(u32::from_be(a.sin_addr.s_addr)))
                }
                libc::AF_INET6 => {
                    let a = &*ifa.ifa_addr.cast::<libc::sockaddr_in6>();
                    IpAddr::V6(Ipv6Addr::from(a.sin6_addr.s6_addr))
                }
                _ => continue,
            }
        };
        // SAFETY: an entry's name is a NUL-terminated string.
        let name = unsafe { std::ffi::CStr::from_ptr(ifa.ifa_name) };
        out.push((name.to_string_lossy().into_owned(), addr));
    }
    // SAFETY: the list getifaddrs made, read no more.
    unsafe { libc::freeifaddrs(head) };
    out
}

/// The CPUs of a sysfs cpu list such as `0-3,8,10-11`.
fn cpu_list(s: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        let bound = |x: &str| x.parse::<usize>().expect("a cpu list holds numbers");
        match part.split_once('-') {
            Some((a, b)) => cpus.extend(bound(a)..=bound(b)),
            None => cpus.push(bound(part)),
        }
    }
    cpus
}

fn read(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// `cpus` by physical core, as the sysfs tree at `sys` gives each CPU's package and core id
/// ([`Node::cores`]).
fn cores_of(sys: &Path, cpus: &[usize]) -> Vec<Vec<usize>> {
    // Each core's (package, core id), where sysfs gives them, and its CPUs.
    let mut ids: Vec<Option<(i64, i64)>> = Vec::new();
    let mut cores: Vec<Vec<usize>> = Vec::new();
    for &c in cpus {
        let at = sys.join(format!("devices/system/cpu/cpu{c}/topology"));
        let id = number(&at.join("physical_package_id")).zip(number(&at.join("core_id")));
        match ids.iter().position(|k| id.is_some() && *k == id) {
            Some(k) => cores[k].push(c),
            None => {
                ids.push(id);
                cores.push(vec![c]);
            }
        }
    }
    cores
}

/// The CPUs the calling thread may run on: the process's, unless the thread is pinned.
pub(crate) fn allowed_cpus() -> Vec<usize> {
    // SAFETY: a zeroed cpu set is a valid one, which sched_getaffinity fills.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::cpu_set_t>();
    // SAFETY: `set` is `size` bytes.
    let rc = unsafe { libc::sched_getaffinity(0, size, &mut set) };
    assert_eq!(
        rc,
        0,
        "sched_getaffinity: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: CPU_ISSET reads the set within its bounds.
    (0..libc::CPU_SETSIZE as usize)
        .filter(|&c| unsafe { libc::CPU_ISSET(c, &set) })
        .collect()
}

impl Topology {
    /// This host's, from `/sys`, with its interfaces' addresses. Logs a host that shows no
    /// physical NIC, as a pod does.
    pub fn read() -> Self {
        let t = Self::read_from(Path::new("/sys"), &allowed_cpus()).with_addrs(&if_addrs());
        if t.nics().all(|n| n.kind != NicKind::Physical) {
            let names: Vec<&str> = t.nics().map(|n| n.name.as_str()).collect();
            eprintln!(
                "tpu-xfer: no physical NIC is visible, as in a pod: the data NICs are the \
                 virtual {names:?}, of unknown PCI function and NUMA node"
            );
        }
        t
    }

    /// The topology of the sysfs tree at `sys`, for a process allowed `allowed` CPUs. A kernel
    /// without NUMA lists no node: the host is then one node 0 of every allowed CPU.
    pub fn read_from(sys: &Path, allowed: &[usize]) -> Self {
        let mut nodes: Vec<Node> = std::fs::read_dir(sys.join("devices/system/node"))
            .into_iter()
            .flatten()
            .filter_map(|e| {
                let e = e.ok()?;
                let id: u32 = e.file_name().to_str()?.strip_prefix("node")?.parse().ok()?;
                let cpus = cpu_list(&read(&e.path().join("cpulist"))?);
                let cpus: Vec<usize> = cpus.into_iter().filter(|c| allowed.contains(c)).collect();
                let cores = cores_of(sys, &cpus);
                Some(Node { id, cpus, cores })
            })
            .collect();
        nodes.sort_by_key(|n| n.id);
        if nodes.is_empty() {
            nodes.push(Node {
                id: 0,
                cpus: allowed.to_vec(),
                cores: cores_of(sys, allowed),
            });
        }
        let mut devices: Vec<Device> = std::fs::read_dir(sys.join("bus/pci/devices"))
            .into_iter()
            .flatten()
            .filter_map(|e| {
                let e = e.ok()?;
                if read(&e.path().join("vendor"))?.trim() != GOOGLE_VENDOR {
                    return None;
                }
                let driver = std::fs::read_link(e.path().join("driver")).ok()?;
                if driver.file_name()? != TPU_DRIVER {
                    return None;
                }
                let node = read(&e.path().join("numa_node"))
                    .and_then(|n| n.trim().parse::<i64>().ok())
                    .and_then(|n| u32::try_from(n).ok());
                Some(Device {
                    pci: e.file_name().to_str()?.to_string(),
                    node,
                })
            })
            .collect();
        devices.sort_by(|a, b| a.pci.cmp(&b.pci));
        let mut read: Vec<(Nic, bool)> = std::fs::read_dir(sys.join("class/net"))
            .into_iter()
            .flatten()
            .filter_map(|e| {
                let e = e.ok()?;
                let name = e.file_name().to_str()?.to_string();
                Some(interface(sys, &e.path(), name))
            })
            .collect();
        read.sort_by(|a, b| a.0.name.cmp(&b.0.name));
        // A TPU function's interface is its chip's, not the host's network.
        let tpu = |n: &Nic| (n.pci.as_ref()).is_some_and(|p| devices.iter().any(|d| d.pci == *p));
        let up = |kinds: &[NicKind]| -> Vec<usize> {
            (read.iter().enumerate())
                .filter(|(_, (n, up))| *up && kinds.contains(&n.kind) && !tpu(n))
                .map(|(k, _)| k)
                .collect()
        };
        // The data NICs are the physical interfaces; where none shows, as in a pod, the virtual
        // ones. Bridges, loopback and, beside a physical NIC, the veths of local containers carry
        // no traffic of the host's own.
        let mut data = up(&[NicKind::Physical]);
        if data.is_empty() {
            data = up(&[NicKind::Virtual, NicKind::Veth]);
        }
        let interfaces = read.into_iter().map(|(n, _)| n).collect();
        Self {
            nodes,
            devices,
            interfaces,
            data,
        }
    }

    /// The topology with `addrs`, by interface name, as its interfaces' addresses.
    pub(crate) fn with_addrs(mut self, addrs: &[(String, IpAddr)]) -> Self {
        for n in &mut self.interfaces {
            n.addrs = (addrs.iter())
                .filter(|(name, _)| *name == n.name)
                .map(|&(_, a)| a)
                .collect();
        }
        self
    }

    /// Every network interface, by name.
    pub fn interfaces(&self) -> &[Nic] {
        &self.interfaces
    }

    /// The data NICs, by name: the physical interfaces that are up and on no TPU function; on a
    /// host that shows none, as a pod does, the virtual and veth interfaces that are up.
    pub fn nics(&self) -> impl Iterator<Item = &Nic> {
        self.data.iter().map(|&k| &self.interfaces[k])
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn node(&self, id: u32) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// The node every TPU function is on: `None` if the host has none, or none reports a node.
    /// Invalid, naming the nodes, if they are on more than one: no one node is theirs.
    pub fn device_node(&self) -> Result<Option<u32>, Error> {
        match &self.devices_by_node()[..] {
            [] => Ok(None),
            [(node, _)] => Ok(*node),
            many => {
                let nodes: Vec<String> = (many.iter())
                    .map(|(n, c)| match n {
                        Some(n) => format!("{c} on node {n}"),
                        None => format!("{c} on no node"),
                    })
                    .collect();
                Err(Error::Invalid(format!(
                    "the TPU functions span NUMA nodes ({}): name a node with `numa` (a device's \
                     is in `tpu_xfer_jax.device_numa`'s map), or take a pool per node",
                    nodes.join(", ")
                )))
            }
        }
    }

    /// The TPU functions per node, by node, those that report none last: each node's and how many.
    pub fn devices_by_node(&self) -> Vec<(Option<u32>, usize)> {
        let mut counts: Vec<(Option<u32>, usize)> = Vec::new();
        for d in &self.devices {
            match counts.iter_mut().find(|(n, _)| *n == d.node) {
                Some((_, c)) => *c += 1,
                None => counts.push((d.node, 1)),
            }
        }
        counts.sort_by_key(|&(n, _)| (n.is_none(), n));
        counts
    }
}

/// Pins the calling thread to `cpus`; leaves it as it is for none.
pub(crate) fn pin_thread(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    // SAFETY: a zeroed cpu set is a valid one; CPU_SET writes within its bounds.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &c in cpus {
        unsafe { libc::CPU_SET(c, &mut set) };
    }
    let size = std::mem::size_of::<libc::cpu_set_t>();
    // SAFETY: `set` is `size` bytes.
    let rc = unsafe { libc::sched_setaffinity(0, size, &set) };
    assert_eq!(
        rc,
        0,
        "sched_setaffinity: {}",
        std::io::Error::last_os_error()
    );
}

/// The node most of the pages of `len` bytes at `addr` that are resident are on, of up to 64
/// pages sampled evenly; `None` if none is resident.
pub(crate) fn node_of(addr: usize, len: u64) -> Option<u32> {
    const PAGE: usize = 4096;
    if len == 0 {
        return None;
    }
    let first = addr / PAGE * PAGE;
    let pages = ((addr + len as usize).div_ceil(PAGE) * PAGE - first) / PAGE;
    let n = pages.min(64);
    let mut at: Vec<*mut libc::c_void> = (0..n)
        .map(|i| (first + i * pages / n * PAGE) as *mut libc::c_void)
        .collect();
    let mut status = vec![0i32; n];
    // SAFETY: move_pages with no target nodes only reports each page's node into `status`.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_move_pages,
            0,
            n as libc::c_ulong,
            at.as_mut_ptr(),
            std::ptr::null::<i32>(),
            status.as_mut_ptr(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for s in status.into_iter().filter(|&s| s >= 0) {
        match counts.iter_mut().find(|(m, _)| *m == s as u32) {
            Some((_, c)) => *c += 1,
            None => counts.push((s as u32, 1)),
        }
    }
    counts.into_iter().max_by_key(|&(_, c)| c).map(|(n, _)| n)
}

/// Fake sysfs trees, for tests.
#[cfg(test)]
pub(crate) mod fake {
    use std::path::Path;

    pub(crate) fn write(path: &Path, body: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    /// A PCI function at `pci` of `vendor` and `device` on `node` (`-1`: none), bound to
    /// `driver` if any.
    pub(crate) fn function(
        sys: &Path,
        pci: &str,
        (vendor, device): (&str, &str),
        driver: Option<&str>,
        node: i32,
    ) {
        let d = sys.join("bus/pci/devices").join(pci);
        write(&d.join("vendor"), &format!("{vendor}\n"));
        write(&d.join("device"), &format!("{device}\n"));
        write(&d.join("numa_node"), &format!("{node}\n"));
        if let Some(driver) = driver {
            let at = sys.join("bus/pci/drivers").join(driver);
            std::fs::create_dir_all(&at).unwrap();
            std::os::unix::fs::symlink(&at, d.join("driver")).unwrap();
        }
    }

    /// A TPU function at `pci` on `node`: Google's vendor id, v5p's device id, bound to vfio-pci.
    pub(crate) fn tpu(sys: &Path, pci: &str, node: i32) {
        function(sys, pci, ("0x1ae0", "0x0062"), Some("vfio-pci"), node);
    }

    /// An interface of /sys/class/net, as [`iface`] writes it.
    pub(crate) struct Iface<'a> {
        pub(crate) name: &'a str,
        /// The PCI function its device is (or, `virtio`, its virtio device is on); none: a
        /// virtual interface.
        pub(crate) pci: Option<&'a str>,
        pub(crate) virtio: bool,
        /// Its `iflink`, if another interface's index (a veth's peer's).
        pub(crate) peer: Option<u32>,
        pub(crate) speed: i64,
        pub(crate) mtu: u32,
        pub(crate) queues: usize,
        pub(crate) bridge: bool,
        pub(crate) loopback: bool,
        pub(crate) operstate: &'a str,
    }

    impl Default for Iface<'_> {
        fn default() -> Self {
            Self {
                name: "eth0",
                pci: None,
                virtio: false,
                peer: None,
                speed: -1,
                mtu: 1500,
                queues: 1,
                bridge: false,
                loopback: false,
                operstate: "up",
            }
        }
    }

    /// Writes interface `f`, of index `index`, into /sys/class/net; its PCI function, if any,
    /// is written first ([`function`]).
    pub(crate) fn iface(sys: &Path, index: u32, f: &Iface) {
        let d = sys.join("class/net").join(f.name);
        let ty = if f.loopback { 772 } else { 1 };
        write(&d.join("type"), &format!("{ty}\n"));
        write(&d.join("ifindex"), &format!("{index}\n"));
        write(&d.join("iflink"), &format!("{}\n", f.peer.unwrap_or(index)));
        write(&d.join("speed"), &format!("{}\n", f.speed));
        write(&d.join("mtu"), &format!("{}\n", f.mtu));
        write(&d.join("operstate"), &format!("{}\n", f.operstate));
        let devtype = if f.bridge { "DEVTYPE=bridge\n" } else { "" };
        write(
            &d.join("uevent"),
            &format!("{devtype}INTERFACE={}\n", f.name),
        );
        if f.bridge {
            std::fs::create_dir_all(d.join("bridge")).unwrap();
        }
        for q in 0..f.queues {
            std::fs::create_dir_all(d.join(format!("queues/rx-{q}"))).unwrap();
            std::fs::create_dir_all(d.join(format!("queues/tx-{q}"))).unwrap();
        }
        if let Some(pci) = f.pci {
            let mut device = sys.join("bus/pci/devices").join(pci);
            if f.virtio {
                device = device.join("virtio1");
                std::fs::create_dir_all(&device).unwrap();
                let driver = sys.join("bus/virtio/drivers/virtio_net");
                std::fs::create_dir_all(&driver).unwrap();
                std::os::unix::fs::symlink(&driver, device.join("driver")).unwrap();
            }
            std::os::unix::fs::symlink(&device, d.join("device")).unwrap();
        }
    }

    /// NUMA node `node` of `cores`, each a physical core's CPUs (its hyperthreads), of package
    /// `node` and core ids in order.
    pub(crate) fn cores(sys: &Path, node: u32, cores: &[&[usize]]) {
        let mut cpus: Vec<usize> = cores.concat();
        cpus.sort_unstable();
        let list: Vec<String> = cpus.iter().map(usize::to_string).collect();
        let at = sys.join(format!("devices/system/node/node{node}/cpulist"));
        write(&at, &format!("{}\n", list.join(",")));
        for (id, core) in cores.iter().enumerate() {
            for c in *core {
                let at = sys.join(format!("devices/system/cpu/cpu{c}/topology"));
                write(&at.join("physical_package_id"), &format!("{node}\n"));
                write(&at.join("core_id"), &format!("{id}\n"));
            }
        }
    }

    /// A v5p host as one host's sysfs showed it: 2 nodes of 4 CPUs; 4 TPU functions, 2 on each node;
    /// Google's gVNIC and NVMe disk on node 0, bound to their own drivers; and a virtio NIC on
    /// node 1.
    pub(crate) fn v5p(sys: &Path) {
        write(&sys.join("devices/system/node/node0/cpulist"), "0-3\n");
        write(&sys.join("devices/system/node/node1/cpulist"), "4-5,6-7\n");
        write(&sys.join("devices/system/node/possible"), "0-1\n");
        for (pci, node) in [
            ("0000:00:03.0", 0),
            ("0000:00:04.0", 0),
            ("0000:80:00.0", 1),
            ("0000:80:01.0", 1),
        ] {
            tpu(sys, pci, node);
        }
        function(sys, "0000:00:05.0", ("0x1ae0", "0x0042"), Some("gve"), 0);
        function(sys, "0000:00:07.0", ("0x1ae0", "0x001f"), Some("nvme"), 0);
        function(
            sys,
            "0000:09:00.0",
            ("0x1af4", "0x1000"),
            Some("virtio-pci"),
            1,
        );
    }
    /// A 7x host's network as a tpu-7x-128 pod sees it: its veth `eth0` (MTU 1460, of no
    /// device) and, if `claimed` (the pod claims both NICs), two gVNICs of 200 Gb/s, MTU 8244
    /// and 16 queues: `eth1` on 0000:00:06.0, node 0, and `eth2` on 0000:c0:04.0, node 1.
    pub(crate) fn x7_network(sys: &Path, claimed: bool) {
        let eth0 = Iface {
            peer: Some(57),
            speed: 10000,
            mtu: 1460,
            ..Iface::default()
        };
        iface(sys, 3, &eth0);
        if !claimed {
            return;
        }
        let gvnics = [("eth1", "0000:00:06.0", 0), ("eth2", "0000:c0:04.0", 1)];
        for (k, (name, pci, node)) in gvnics.into_iter().enumerate() {
            function(sys, pci, ("0x1ae0", "0x0042"), Some("gve"), node);
            let nic = Iface {
                name,
                pci: Some(pci),
                speed: 200_000,
                mtu: 8244,
                queues: 16,
                ..Iface::default()
            };
            iface(sys, 4 + k as u32, &nic);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::{cores, function, iface, tpu, v5p, x7_network, Iface};
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// The data NICs of `sys`, with `addrs`.
    fn nics(sys: &Path, addrs: &[(&str, &str)]) -> Vec<Nic> {
        let addrs: Vec<(String, IpAddr)> = (addrs.iter())
            .map(|&(n, a)| (n.to_string(), ip(a)))
            .collect();
        let t = Topology::read_from(sys, &[0]).with_addrs(&addrs);
        t.nics().cloned().collect()
    }

    /// A host's loopback, a docker bridge and a container's veth: none is a data NIC.
    fn plumbing(sys: &Path) {
        let lo = Iface {
            name: "lo",
            loopback: true,
            operstate: "unknown",
            ..Iface::default()
        };
        iface(sys, 1, &lo);
        let docker = Iface {
            name: "docker0",
            bridge: true,
            ..Iface::default()
        };
        iface(sys, 4, &docker);
        let veth = Iface {
            name: "veth3a1f",
            peer: Some(9),
            speed: 10000,
            ..Iface::default()
        };
        iface(sys, 8, &veth);
    }

    #[test]
    fn a_hosts_one_nic_is_its_physical_interface_and_loopback_bridges_and_veths_are_not() {
        let sys = tempfile::tempdir().unwrap();
        v5p(sys.path());
        plumbing(sys.path());
        // On the v5p host's gVNIC, 0000:00:05.0, on node 0.
        let ens5 = Iface {
            name: "ens5",
            pci: Some("0000:00:05.0"),
            speed: 200_000,
            mtu: 8896,
            queues: 16,
            ..Iface::default()
        };
        iface(sys.path(), 2, &ens5);
        let addrs = [
            ("ens5", "10.0.0.2"),
            ("ens5", "fe80::1"),
            ("lo", "127.0.0.1"),
        ];
        let want = Nic {
            name: "ens5".into(),
            kind: NicKind::Physical,
            pci: Some("0000:00:05.0".into()),
            driver: Some("gve".into()),
            speed_mbps: Some(200_000),
            mtu: Some(8896),
            node: Some(0),
            addrs: vec![ip("10.0.0.2"), ip("fe80::1")],
            rx_queues: 16,
            tx_queues: 16,
        };
        assert_eq!(nics(sys.path(), &addrs), [want]);
        // Every interface is listed, each of its kind.
        let t = Topology::read_from(sys.path(), &[0]);
        let kinds: Vec<(&str, NicKind)> = (t.interfaces().iter())
            .map(|n| (n.name.as_str(), n.kind))
            .collect();
        let want = [
            ("docker0", NicKind::Bridge),
            ("ens5", NicKind::Physical),
            ("lo", NicKind::Loopback),
            ("veth3a1f", NicKind::Veth),
        ];
        assert_eq!(kinds, want);
        let veth = &t.interfaces()[3];
        assert_eq!(
            (veth.pci.as_deref(), veth.node, veth.speed_mbps),
            (None, None, Some(10000))
        );
    }

    #[test]
    fn two_nics_are_each_on_their_node_and_a_tpu_functions_or_a_down_interface_is_not_one() {
        let sys = tempfile::tempdir().unwrap();
        plumbing(sys.path());
        function(
            sys.path(),
            "0000:00:05.0",
            ("0x1ae0", "0x0042"),
            Some("gve"),
            0,
        );
        // A virtio NIC on node 1: its virtio device reports no node, its PCI function does.
        let virtio = ("0x1af4", "0x1041");
        function(sys.path(), "0000:80:05.0", virtio, Some("virtio-pci"), 1);
        function(sys.path(), "0000:80:06.0", virtio, Some("virtio-pci"), 1);
        tpu(sys.path(), "0000:00:04.0", 0);
        let ens5 = Iface {
            name: "ens5",
            pci: Some("0000:00:05.0"),
            speed: 100_000,
            ..Iface::default()
        };
        let ens6 = Iface {
            name: "ens6",
            pci: Some("0000:80:05.0"),
            virtio: true,
            ..Iface::default()
        };
        let down = Iface {
            name: "ens7",
            pci: Some("0000:80:06.0"),
            virtio: true,
            operstate: "down",
            ..Iface::default()
        };
        let on_tpu = Iface {
            name: "tpu0",
            pci: Some("0000:00:04.0"),
            ..Iface::default()
        };
        for (k, f) in [ens5, ens6, down, on_tpu].iter().enumerate() {
            iface(sys.path(), 10 + k as u32, f);
        }
        let got = nics(sys.path(), &[("ens5", "10.0.0.2"), ("ens6", "10.1.0.2")]);
        let facts: Vec<_> = (got.iter())
            .map(|n| {
                (
                    n.name.as_str(),
                    n.pci.as_deref(),
                    n.driver.as_deref(),
                    n.node,
                )
            })
            .collect();
        let want = [
            ("ens5", Some("0000:00:05.0"), Some("gve"), Some(0)),
            ("ens6", Some("0000:80:05.0"), Some("virtio_net"), Some(1)),
        ];
        assert_eq!(facts, want);
        assert_eq!(got[1].addrs, [ip("10.1.0.2")]);
        assert_eq!(
            (got[0].speed_mbps, got[1].speed_mbps),
            (Some(100_000), None)
        );
    }

    #[test]
    fn a_pods_virtual_eth0_is_its_one_nic_of_no_pci_function_or_node() {
        let sys = tempfile::tempdir().unwrap();
        v5p(sys.path());
        let lo = Iface {
            name: "lo",
            loopback: true,
            operstate: "unknown",
            ..Iface::default()
        };
        iface(sys.path(), 1, &lo);
        // As the v5p and 7x pods' eth0 reads: a veth of the host's, nominally 10000 Mb/s.
        let eth0 = Iface {
            peer: Some(57),
            speed: 10000,
            mtu: 1460,
            ..Iface::default()
        };
        iface(sys.path(), 3, &eth0);
        let want = Nic {
            name: "eth0".into(),
            kind: NicKind::Veth,
            speed_mbps: Some(10000),
            mtu: Some(1460),
            addrs: vec![ip("10.0.0.2")],
            rx_queues: 1,
            tx_queues: 1,
            ..Nic::default()
        };
        assert_eq!(nics(sys.path(), &[("eth0", "10.0.0.2")]), [want]);
    }

    #[test]
    fn a_pods_veth_is_a_data_nic_only_where_no_physical_nic_shows() {
        for claimed in [false, true] {
            let sys = tempfile::tempdir().unwrap();
            x7_network(sys.path(), claimed);
            let addrs = [
                ("eth0", "10.0.0.2"),
                ("eth1", "10.1.0.2"),
                ("eth2", "10.2.0.2"),
            ];
            let got = nics(sys.path(), &addrs);
            let names: Vec<&str> = got.iter().map(|n| n.name.as_str()).collect();
            let nodes: Vec<Option<u32>> = got.iter().map(|n| n.node).collect();
            if claimed {
                // Beside the gVNICs, the pod's veth is no data NIC.
                assert_eq!(
                    (names, nodes),
                    (vec!["eth1", "eth2"], vec![Some(0), Some(1)])
                );
            } else {
                assert_eq!(names, ["eth0"]);
            }
        }
    }

    #[test]
    fn pci_addresses_are_told_from_other_names() {
        assert!(is_pci("0000:80:05.0") && is_pci("0000:00:1f.7"));
        for s in [
            "virtio1",
            "pci0000:00",
            "0000:80:05",
            "0000:80:05.0.1",
            "000g:80:05.0",
        ] {
            assert!(!is_pci(s), "{s}");
        }
    }

    #[test]
    fn this_hosts_interfaces_have_their_addresses_and_loopback_is_no_data_nic() {
        let t = Topology::read();
        let lo = t.interfaces().iter().find(|n| n.kind == NicKind::Loopback);
        let lo = lo.expect("a host has a loopback interface");
        assert!(lo.addrs.contains(&ip("127.0.0.1")), "{lo:?}");
        assert!(t.nics().all(|n| n.kind != NicKind::Loopback), "{t:?}");
    }

    #[test]
    fn the_topology_lists_each_nodes_allowed_cpus_and_the_tpu_functions_nodes() {
        let sys = tempfile::tempdir().unwrap();
        v5p(sys.path());
        let t = Topology::read_from(sys.path(), &[1, 2, 3, 4, 5, 6, 7]);
        // The tree gives no CPU's core: each CPU is a core of its own.
        let nodes = [
            Node {
                id: 0,
                cpus: vec![1, 2, 3],
                cores: vec![vec![1], vec![2], vec![3]],
            },
            Node {
                id: 1,
                cpus: vec![4, 5, 6, 7],
                cores: vec![vec![4], vec![5], vec![6], vec![7]],
            },
        ];
        assert_eq!(t.nodes(), &nodes[..]);
        let tpus: Vec<(&str, Option<u32>)> = (t.devices().iter())
            .map(|d| (d.pci.as_str(), d.node))
            .collect();
        // Not the gVNIC, the disk or the NIC: functions of other drivers or vendors.
        let want = [
            ("0000:00:03.0", Some(0)),
            ("0000:00:04.0", Some(0)),
            ("0000:80:00.0", Some(1)),
            ("0000:80:01.0", Some(1)),
        ];
        assert_eq!(tpus, want);
        assert_eq!(t.devices_by_node(), [(Some(0), 2), (Some(1), 2)]);
        let e = t.device_node().unwrap_err().to_string();
        assert!(e.contains("2 on node 0, 2 on node 1"), "{e}");
    }

    #[test]
    fn workers_take_a_core_each_of_their_node_and_leave_the_other_cores_cpus_free() {
        let sys = tempfile::tempdir().unwrap();
        // Two nodes of 3 cores, each core 2 hyperthreads, the siblings numbered apart as on a
        // Xeon host.
        cores(sys.path(), 0, &[&[0, 6], &[1, 7], &[2, 8]]);
        cores(sys.path(), 1, &[&[3, 9], &[4, 10], &[5, 11]]);
        let t = Topology::read_from(sys.path(), &(0..12).collect::<Vec<_>>());
        let [n0, n1] = t.nodes() else { panic!("{t:?}") };
        assert_eq!(n0.cores, [[0, 6], [1, 7], [2, 8]]);
        assert_eq!(n0.worker_cpus(2), [[0, 6], [1, 7]]);
        assert_eq!(n1.worker_cpus(2), [[3, 9], [4, 10]]);
        assert_eq!(n0.worker_free_cpus(2), [2, 8]);
        assert_eq!(n1.worker_free_cpus(2), [5, 11]);
        // As many workers as cores leave none free; more than the node has cores fall back to
        // all the node's CPUs each, which leaves none free either.
        assert_eq!(n0.worker_free_cpus(3), Vec::<usize>::new());
        let all = vec![0, 1, 2, 6, 7, 8];
        assert_eq!(n0.worker_cpus(4), vec![all; 4]);
        assert_eq!(n0.worker_free_cpus(4), Vec::<usize>::new());
    }

    #[test]
    fn workers_and_their_free_cpus_keep_to_the_cpus_this_process_may_run_on() {
        let sys = tempfile::tempdir().unwrap();
        cores(sys.path(), 0, &[&[0, 6], &[1, 7], &[2, 8]]);
        cores(sys.path(), 1, &[&[3, 9], &[4, 10], &[5, 11]]);
        // Not allowed: CPU 0's sibling, the whole of core 1 and every CPU of node 1.
        let t = Topology::read_from(sys.path(), &[0, 2, 8]);
        let [n0, n1] = t.nodes() else { panic!("{t:?}") };
        assert_eq!(n0.cores, [vec![0], vec![2, 8]]);
        assert_eq!(n0.worker_cpus(1), [[0]]);
        assert_eq!(n0.worker_free_cpus(1), [2, 8]);
        // Fewer allowed cores than workers: every worker on the node's allowed CPUs.
        assert_eq!(n0.worker_cpus(3), vec![vec![0, 2, 8]; 3]);
        // A node with no allowed CPU: its workers unpinned, and none free.
        assert!(n1.cpus.is_empty() && n1.cores.is_empty(), "{n1:?}");
        assert_eq!(n1.worker_cpus(2), vec![Vec::<usize>::new(); 2]);
        assert_eq!(n1.worker_free_cpus(2), Vec::<usize>::new());
    }

    #[test]
    fn a_host_without_nodes_is_one_node_and_devices_without_a_node_place_nothing() {
        let sys = tempfile::tempdir().unwrap();
        tpu(sys.path(), "0000:00:04.0", -1);
        let t = Topology::read_from(sys.path(), &[0, 1]);
        let one = Node {
            id: 0,
            cpus: vec![0, 1],
            cores: vec![vec![0], vec![1]],
        };
        assert_eq!(t.nodes(), &[one]);
        assert_eq!(t.devices()[0].node, None);
        assert_eq!(t.device_node().unwrap(), None);
        assert_eq!(t.devices_by_node(), [(None, 1)]);
    }

    #[test]
    fn tpus_on_one_node_place_there_whatever_googles_other_functions_are_on() {
        let sys = tempfile::tempdir().unwrap();
        tpu(sys.path(), "0000:80:00.0", 1);
        tpu(sys.path(), "0000:80:01.0", 1);
        // Of Google's vendor id, on node 0: a gVNIC, and a function bound to no driver.
        function(
            sys.path(),
            "0000:00:05.0",
            ("0x1ae0", "0x0042"),
            Some("gve"),
            0,
        );
        function(sys.path(), "0000:00:06.0", ("0x1ae0", "0x0062"), None, 0);
        let t = Topology::read_from(sys.path(), &[0]);
        assert_eq!(t.devices().len(), 2);
        assert_eq!(t.device_node().unwrap(), Some(1));
        // A host with no TPU function has no devices' node.
        let none = tempfile::tempdir().unwrap();
        function(
            none.path(),
            "0000:00:05.0",
            ("0x1ae0", "0x0042"),
            Some("gve"),
            0,
        );
        let t = Topology::read_from(none.path(), &[0]);
        assert!(t.devices().is_empty());
        assert_eq!(t.device_node().unwrap(), None);
        assert_eq!(t.devices_by_node(), []);
    }

    #[test]
    fn this_hosts_topology_has_a_node_with_an_allowed_cpu() {
        let t = Topology::read();
        assert!(t.nodes().iter().any(|n| !n.cpus.is_empty()), "{t:?}");
    }

    #[test]
    fn the_node_of_touched_memory_is_read_back_and_of_untouched_memory_is_none() {
        let mut v = vec![1u8; 1 << 20];
        let node = node_of(v.as_mut_ptr() as usize, v.len() as u64);
        let t = Topology::read();
        assert!(node.is_some_and(|n| t.node(n).is_some()), "{node:?} {t:?}");
        assert_eq!(node_of(v.as_ptr() as usize, 0), None);
    }
}
