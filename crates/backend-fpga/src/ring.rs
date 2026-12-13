//! Lock-free single-producer / single-consumer host ring buffers and descriptor ABI.
//!
//! `DescriptorSlot` and `CompletionSlot` define the fixed-size `#[repr(C)]` wire entries for
//! descriptor-bypass XDMA/QDMA submission and completion rings. `HostRing<T>` provides a
//! zero-allocation, wait-free SPSC ring buffer with `Acquire`/`Release` ordering.

use core::cell::UnsafeCell;
use core::fmt;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Lock-free host-RAM submission descriptor for descriptor-bypass XDMA/QDMA rings.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DescriptorSlot {
    pub sequence: u64,
    pub weight_ddr_addr: u64,
    pub activation_host_addr: u64,
    pub result_host_addr: u64,
    pub row_count: u32,
    pub super_blocks_per_row: u32,
    pub column_count: u16,
    pub format_code: u16,
    pub flags: u32,
}

/// Lock-free host-RAM completion entry written by the FPGA write-back engine.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompletionSlot {
    pub sequence: u64,
    pub status: u32,
    pub cycles: u32,
}

const _: () = {
    assert!(size_of::<DescriptorSlot>() == 48);
    assert!(align_of::<DescriptorSlot>() == 8);
    assert!(size_of::<CompletionSlot>() == 16);
    assert!(align_of::<CompletionSlot>() == 8);
};

/// Ring configuration errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RingError {
    InvalidCapacity { requested: usize },
}

impl fmt::Display for RingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapacity { requested } => {
                write!(f, "ring capacity {requested} must be a power of two >= 2")
            }
        }
    }
}

impl std::error::Error for RingError {}

/// Cache-line-padded atomic index to prevent false sharing between producer and consumer cores.
#[repr(align(64))]
#[derive(Debug)]
struct CachePaddedAtomic(AtomicUsize);

struct RingInner<T: Copy + Default> {
    mask: usize,
    capacity: usize,
    slots: Box<[UnsafeCell<T>]>,
    /// Next slot index to write (owned by producer; read by consumer with `Acquire`).
    tail: CachePaddedAtomic,
    /// Next slot index to read (owned by consumer; read by producer with `Acquire`).
    head: CachePaddedAtomic,
}

// SAFETY: `RingInner<T>` is only shared via one `RingProducer<T>` and one `RingConsumer<T>`.
// Disjoint slot ownership is strictly enforced by `head` and `tail` with `Acquire`/`Release`
// synchronization, and `T: Copy + Send` has no drop glue or aliased references.
unsafe impl<T: Copy + Default + Send> Send for RingInner<T> {}
// SAFETY: Same SPSC invariant as above; producer only mutates `tail` and slots in
// `[tail .. head + capacity)`, while consumer only mutates `head` and reads slots in `[head .. tail)`.
unsafe impl<T: Copy + Default + Send> Sync for RingInner<T> {}

impl<T: Copy + Default> fmt::Debug for RingInner<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RingInner")
            .field("capacity", &self.capacity)
            .field("head", &self.head.0.load(Ordering::Relaxed))
            .field("tail", &self.tail.0.load(Ordering::Relaxed))
            .finish()
    }
}

/// Producer handle of a lock-free SPSC host ring.
///
/// `!Sync` so only one thread may push at a time; `Send` so ownership can transfer between threads.
#[derive(Debug)]
pub struct RingProducer<T: Copy + Default> {
    inner: Arc<RingInner<T>>,
    _not_sync: core::marker::PhantomData<*mut ()>,
}

// SAFETY: `RingProducer` holds unique producer rights over `RingInner<T>`.
unsafe impl<T: Copy + Default + Send> Send for RingProducer<T> {}

/// Consumer handle of a lock-free SPSC host ring.
///
/// `!Sync` so only one thread may pop at a time; `Send` so ownership can transfer between threads.
#[derive(Debug)]
pub struct RingConsumer<T: Copy + Default> {
    inner: Arc<RingInner<T>>,
    _not_sync: core::marker::PhantomData<*mut ()>,
}

// SAFETY: `RingConsumer` holds unique consumer rights over `RingInner<T>`.
unsafe impl<T: Copy + Default + Send> Send for RingConsumer<T> {}

/// Creates a bounded, power-of-two, lock-free SPSC ring buffer pair `(producer, consumer)`.
///
/// Allocates the full backing array once up front; `try_push` and `try_pop` never allocate
/// or take locks.
pub fn spsc_ring<T: Copy + Default>(
    capacity: usize,
) -> Result<(RingProducer<T>, RingConsumer<T>), RingError> {
    if capacity < 2 || !capacity.is_power_of_two() {
        return Err(RingError::InvalidCapacity {
            requested: capacity,
        });
    }
    let mut vec = Vec::with_capacity(capacity);
    for _ in 0..capacity {
        vec.push(UnsafeCell::new(T::default()));
    }
    let inner = Arc::new(RingInner {
        mask: capacity - 1,
        capacity,
        slots: vec.into_boxed_slice(),
        tail: CachePaddedAtomic(AtomicUsize::new(0)),
        head: CachePaddedAtomic(AtomicUsize::new(0)),
    });
    Ok((
        RingProducer {
            inner: Arc::clone(&inner),
            _not_sync: core::marker::PhantomData,
        },
        RingConsumer {
            inner,
            _not_sync: core::marker::PhantomData,
        },
    ))
}

impl<T: Copy + Default> RingProducer<T> {
    /// Total slot capacity of the ring.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Approximate number of occupied slots currently in the ring.
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attempts to enqueue `item` without blocking. Returns `Err(item)` if the ring is full.
    pub fn try_push(&mut self, item: T) -> Result<(), T> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.inner.capacity {
            return Err(item);
        }
        let idx = tail & self.inner.mask;
        // SAFETY: `tail - head < capacity`, so the consumer cannot read slot `idx` until
        // `tail` is published with `Release` below, and `&mut self` guarantees unique producer access.
        unsafe {
            *self.inner.slots[idx].get() = item;
        }
        self.inner
            .tail
            .0
            .store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

impl<T: Copy + Default> RingConsumer<T> {
    /// Total slot capacity of the ring.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Approximate number of items currently available to pop.
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        let head = self.inner.head.0.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attempts to dequeue the next item without blocking. Returns `None` if empty.
    pub fn try_pop(&mut self) -> Option<T> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.inner.mask;
        // SAFETY: `head != tail` observed with `Acquire`, so the producer has finished writing
        // slot `idx` and will not reuse it until `head` is advanced with `Release` below.
        let item = unsafe { *self.inner.slots[idx].get() };
        self.inner
            .head
            .0
            .store(head.wrapping_add(1), Ordering::Release);
        Some(item)
    }
}

/// Paired host submission (`DescriptorSlot`) and completion (`CompletionSlot`) rings.
#[derive(Debug)]
pub struct HostRingPair {
    pub submit_tx: RingProducer<DescriptorSlot>,
    pub submit_rx: RingConsumer<DescriptorSlot>,
    pub complete_tx: RingProducer<CompletionSlot>,
    pub complete_rx: RingConsumer<CompletionSlot>,
}

impl HostRingPair {
    /// Allocates paired submission and completion SPSC rings of `capacity` slots each.
    pub fn new(capacity: usize) -> Result<Self, RingError> {
        let (submit_tx, submit_rx) = spsc_ring(capacity)?;
        let (complete_tx, complete_rx) = spsc_ring(capacity)?;
        Ok(Self {
            submit_tx,
            submit_rx,
            complete_tx,
            complete_rx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn spsc_ring_rejects_non_power_of_two_capacities() {
        assert!(matches!(
            spsc_ring::<DescriptorSlot>(0),
            Err(RingError::InvalidCapacity { requested: 0 })
        ));
        assert!(matches!(
            spsc_ring::<DescriptorSlot>(1),
            Err(RingError::InvalidCapacity { requested: 1 })
        ));
        assert!(matches!(
            spsc_ring::<DescriptorSlot>(3),
            Err(RingError::InvalidCapacity { requested: 3 })
        ));
    }

    #[test]
    fn spsc_ring_enforces_full_empty_and_fifo_order() -> Result<(), RingError> {
        let (mut tx, mut rx) = spsc_ring::<CompletionSlot>(4)?;
        assert!(rx.try_pop().is_none());
        assert!(tx.is_empty());

        for seq in 1..=4u64 {
            let slot = CompletionSlot {
                sequence: seq,
                status: 2,
                cycles: seq as u32 * 100,
            };
            assert!(tx.try_push(slot).is_ok());
        }
        assert_eq!(tx.len(), 4);
        let overflow = CompletionSlot {
            sequence: 5,
            status: 2,
            cycles: 500,
        };
        assert_eq!(tx.try_push(overflow), Err(overflow));

        for seq in 1..=4u64 {
            let got = rx.try_pop();
            assert_eq!(
                got,
                Some(CompletionSlot {
                    sequence: seq,
                    status: 2,
                    cycles: seq as u32 * 100,
                })
            );
        }
        assert!(rx.try_pop().is_none());
        Ok(())
    }

    #[test]
    fn spsc_ring_cross_thread_preserves_every_descriptor() -> Result<(), RingError> {
        let (mut tx, mut rx) = spsc_ring::<DescriptorSlot>(64)?;
        let total = 20_000u64;

        let producer = thread::spawn(move || {
            for seq in 0..total {
                let mut desc = DescriptorSlot {
                    sequence: seq,
                    weight_ddr_addr: seq * 4096,
                    activation_host_addr: 0x7FF0_0000,
                    result_host_addr: 0x7FF8_0000,
                    row_count: 64,
                    super_blocks_per_row: 20,
                    column_count: 3,
                    format_code: 1,
                    flags: 0,
                };
                while let Err(returned) = tx.try_push(desc) {
                    desc = returned;
                    thread::yield_now();
                }
            }
        });

        let mut received = 0u64;
        while received < total {
            if let Some(desc) = rx.try_pop() {
                assert_eq!(desc.sequence, received);
                assert_eq!(desc.weight_ddr_addr, received * 4096);
                assert_eq!(desc.column_count, 3);
                received += 1;
            } else {
                thread::yield_now();
            }
        }
        assert!(producer.join().is_ok());
        assert_eq!(received, total);
        Ok(())
    }
}
