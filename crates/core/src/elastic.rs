//! Elastic element storage: reserve a capacity up front, commit physical backing only as
//! elements come into use, and release it when they go out of use.
//!
//! A [`ElasticSlice`] is a fixed-capacity window of elements whose visible length
//! ([`ElasticSlice::committed_len`]) grows through [`ElasticSlice::commit_to`] and shrinks
//! through [`ElasticSlice::shrink_to`]. Newly committed elements are always zero, and
//! shrinking releases the discarded backing so a later re-commit observes clean zeroes
//! again. The reserved capacity never moves: element indices stay stable for the slice's
//! whole lifetime.
//!
//! Two allocators live here, both pure safe Rust:
//!
//! - [`EagerHeapAllocator`] commits the whole capacity immediately. It is the default, so
//!   callers that construct caches without an allocator keep exactly the eager behavior
//!   they always had.
//! - [`ElasticHeapAllocator`] commits only what is asked for, growing a heap `Vec` on
//!   demand and releasing it on shrink. It is the portable fallback where the operating
//!   system's virtual-memory allocator (see `fwe-expert-store`) is unavailable, and the
//!   reference behavior the virtual allocator must match bit-for-bit.

use core::fmt;

use crate::rope::MropePosition;

/// Why an elastic allocation, commit, or shrink failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElasticAllocError {
    /// The requested capacity (or an element-count arithmetic over it) does not fit.
    CapacityOverflow,
    /// A target element count lies outside the slice's reserved capacity.
    OutOfRange { target: usize, capacity: usize },
    /// The operating system refused to commit the physical backing.
    CommitFailed(String),
}

impl fmt::Display for ElasticAllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityOverflow => f.write_str("elastic capacity arithmetic overflows"),
            Self::OutOfRange { target, capacity } => write!(
                f,
                "elastic target {target} elements exceeds reserved capacity {capacity}"
            ),
            Self::CommitFailed(err) => write!(f, "elastic commit failed: {err}"),
        }
    }
}

impl std::error::Error for ElasticAllocError {}

/// A fixed-capacity element window whose committed length grows and shrinks on demand.
///
/// Every element in `0..capacity` has a stable index for the slice's whole lifetime. Only
/// `committed_len` elements are backed by usable (zero-initialized) memory and visible
/// through [`Self::as_slice`] / [`Self::as_mut_slice`].
pub trait ElasticSlice<T: Copy + Default + 'static>: fmt::Debug + Send + Sync {
    /// The logical reserved element ceiling. Element indices below this never move.
    fn capacity(&self) -> usize;

    /// The number of elements currently backed and visible (`0 <= len <= capacity`).
    fn committed_len(&self) -> usize;

    /// Physical/heap bytes the committed backing occupies right now. An allocator that
    /// commits its whole reservation eagerly keeps reporting the full reserved span even
    /// while `committed_len` is smaller.
    fn committed_bytes(&self) -> usize;

    /// Bytes of the full reserved span (`capacity` elements).
    fn reserved_bytes(&self) -> usize;

    /// The committed elements (`len == committed_len`).
    fn as_slice(&self) -> &[T];

    /// The committed elements, mutable (`len == committed_len`).
    fn as_mut_slice(&mut self) -> &mut [T];

    /// Grows the committed length to at least `min_elems`, with every newly committed
    /// element zero. Idempotent when `min_elems <= committed_len`. Fails without mutating
    /// anything when `min_elems > capacity`.
    fn commit_to(&mut self, min_elems: usize) -> Result<(), ElasticAllocError>;

    /// Shrinks the committed length to `keep_elems`, releasing (or zeroing) the discarded
    /// backing so a later [`Self::commit_to`] observes clean zeroes. Fails without mutating
    /// anything when `keep_elems > committed_len`.
    fn shrink_to(&mut self, keep_elems: usize) -> Result<(), ElasticAllocError>;

    /// A deep copy of this slice with the same capacity and committed length.
    fn clone_box(&self) -> Result<Box<dyn ElasticSlice<T>>, ElasticAllocError>;
}

/// The slice [`EagerHeapAllocator`] hands out: the whole capacity is one zero-initialized
/// heap allocation for the slice's whole lifetime, and the committed window is a prefix of
/// it. `shrink_to` zeroes the discarded tail in place rather than freeing it, so re-commit
/// sees clean zeroes and no reallocation ever happens.
#[derive(Debug, Clone)]
pub struct EagerSlice<T: Copy + Default> {
    data: Vec<T>,
    committed_len: usize,
}

impl<T: Copy + Default> EagerSlice<T> {
    fn new(capacity: usize) -> Result<Self, ElasticAllocError> {
        Self::checked_bytes(capacity)?;
        Ok(Self {
            data: vec![T::default(); capacity],
            committed_len: capacity,
        })
    }

    fn checked_bytes(elems: usize) -> Result<usize, ElasticAllocError> {
        elems
            .checked_mul(core::mem::size_of::<T>())
            .filter(|&b| isize::try_from(b).is_ok())
            .ok_or(ElasticAllocError::CapacityOverflow)
    }
}

impl<T: Copy + Default + 'static + Send + Sync + fmt::Debug> ElasticSlice<T> for EagerSlice<T> {
    fn capacity(&self) -> usize {
        self.data.len()
    }

    fn committed_len(&self) -> usize {
        self.committed_len
    }

    fn committed_bytes(&self) -> usize {
        // The backing is one eager allocation held for the slice's lifetime, whatever the
        // committed window currently is.
        self.data.len() * core::mem::size_of::<T>()
    }

    fn reserved_bytes(&self) -> usize {
        self.data.len() * core::mem::size_of::<T>()
    }

    fn as_slice(&self) -> &[T] {
        &self.data[..self.committed_len]
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[..self.committed_len]
    }

    fn commit_to(&mut self, min_elems: usize) -> Result<(), ElasticAllocError> {
        if min_elems <= self.committed_len {
            return Ok(());
        }
        if min_elems > self.data.len() {
            return Err(ElasticAllocError::OutOfRange {
                target: min_elems,
                capacity: self.data.len(),
            });
        }
        // Everything past the committed window is always zero: writes only touch
        // `[..committed_len]` and `shrink_to` zeroes what it gives up.
        self.committed_len = min_elems;
        Ok(())
    }

    fn shrink_to(&mut self, keep_elems: usize) -> Result<(), ElasticAllocError> {
        if keep_elems > self.committed_len {
            return Err(ElasticAllocError::OutOfRange {
                target: keep_elems,
                capacity: self.committed_len,
            });
        }
        for slot in &mut self.data[keep_elems..self.committed_len] {
            *slot = T::default();
        }
        self.committed_len = keep_elems;
        Ok(())
    }

    fn clone_box(&self) -> Result<Box<dyn ElasticSlice<T>>, ElasticAllocError> {
        Ok(Box::new(self.clone()))
    }
}

/// The slice [`ElasticHeapAllocator`] hands out: a heap `Vec` whose length is the
/// committed element count, grown by `commit_to` and released by `shrink_to`.
#[derive(Debug, Clone)]
pub struct ElasticVec<T: Copy + Default> {
    data: Vec<T>,
    capacity: usize,
}

impl<T: Copy + Default> ElasticVec<T> {
    fn new(capacity: usize, initial_committed: usize) -> Result<Self, ElasticAllocError> {
        if initial_committed > capacity {
            return Err(ElasticAllocError::OutOfRange {
                target: initial_committed,
                capacity,
            });
        }
        let _ = Self::checked_bytes(capacity)?;
        Ok(Self {
            data: vec![T::default(); initial_committed],
            capacity,
        })
    }

    fn checked_bytes(elems: usize) -> Result<usize, ElasticAllocError> {
        elems
            .checked_mul(core::mem::size_of::<T>())
            .filter(|&b| isize::try_from(b).is_ok())
            .ok_or(ElasticAllocError::CapacityOverflow)
    }
}

impl<T: Copy + Default + 'static + Send + Sync + fmt::Debug> ElasticSlice<T> for ElasticVec<T> {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn committed_len(&self) -> usize {
        self.data.len()
    }

    fn committed_bytes(&self) -> usize {
        self.data.len() * core::mem::size_of::<T>()
    }

    fn reserved_bytes(&self) -> usize {
        self.capacity * core::mem::size_of::<T>()
    }

    fn as_slice(&self) -> &[T] {
        &self.data
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    fn commit_to(&mut self, min_elems: usize) -> Result<(), ElasticAllocError> {
        if min_elems <= self.data.len() {
            return Ok(());
        }
        if min_elems > self.capacity {
            return Err(ElasticAllocError::OutOfRange {
                target: min_elems,
                capacity: self.capacity,
            });
        }
        Self::checked_bytes(min_elems)?;
        self.data.resize(min_elems, T::default());
        Ok(())
    }

    fn shrink_to(&mut self, keep_elems: usize) -> Result<(), ElasticAllocError> {
        if keep_elems > self.data.len() {
            return Err(ElasticAllocError::OutOfRange {
                target: keep_elems,
                capacity: self.data.len(),
            });
        }
        self.data.truncate(keep_elems);
        self.data.shrink_to_fit();
        Ok(())
    }

    fn clone_box(&self) -> Result<Box<dyn ElasticSlice<T>>, ElasticAllocError> {
        Ok(Box::new(self.clone()))
    }
}

/// Builds elastic slices. Every constructor reserves `capacity` elements of address space
/// and commits the first `initial_committed` of them.
pub trait ElasticAllocator: fmt::Debug + Send + Sync {
    /// Reserves `capacity` bytes, committing `initial_committed` of them.
    fn alloc_u8(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u8>>, ElasticAllocError>;

    /// Reserves `capacity` `u16`s, committing `initial_committed` of them.
    fn alloc_u16(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u16>>, ElasticAllocError>;

    /// Reserves `capacity` `f32`s, committing `initial_committed` of them.
    fn alloc_f32(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<f32>>, ElasticAllocError>;

    /// Reserves `capacity` `bool`s, committing `initial_committed` of them (`false` is the
    /// all-zero byte pattern, so an uncommitted page reads as all-`false`).
    fn alloc_bool(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<bool>>, ElasticAllocError>;

    /// Reserves `capacity` [`MropePosition`]s, committing `initial_committed` of them
    /// (`MropePosition::text(0)` is the all-zero byte pattern).
    fn alloc_mrope(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<MropePosition>>, ElasticAllocError>;
}

/// The default allocator: commit the whole capacity immediately.
///
/// Caches built through it behave exactly like eagerly `vec![zero; capacity]`-allocated
/// storage, which is what every constructor used before elastic storage existed. The
/// `initial_committed` argument only has to stay within `capacity`; the whole reservation
/// is committed and zeroed either way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EagerHeapAllocator;

impl ElasticAllocator for EagerHeapAllocator {
    fn alloc_u8(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u8>>, ElasticAllocError> {
        validate_initial(capacity, initial_committed)?;
        Ok(Box::new(EagerSlice::new(capacity)?))
    }

    fn alloc_u16(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u16>>, ElasticAllocError> {
        validate_initial(capacity, initial_committed)?;
        Ok(Box::new(EagerSlice::new(capacity)?))
    }

    fn alloc_f32(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<f32>>, ElasticAllocError> {
        validate_initial(capacity, initial_committed)?;
        Ok(Box::new(EagerSlice::new(capacity)?))
    }

    fn alloc_bool(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<bool>>, ElasticAllocError> {
        validate_initial(capacity, initial_committed)?;
        Ok(Box::new(EagerSlice::new(capacity)?))
    }

    fn alloc_mrope(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<MropePosition>>, ElasticAllocError> {
        validate_initial(capacity, initial_committed)?;
        Ok(Box::new(EagerSlice::new(capacity)?))
    }
}

/// The portable on-demand allocator: a heap `Vec` that grows on commit and releases on
/// shrink. Used where the operating system's virtual-memory allocator is unavailable and
/// as the elastic reference behavior in pure-`fwe-core` and `fwe-runtime` tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ElasticHeapAllocator;

impl ElasticAllocator for ElasticHeapAllocator {
    fn alloc_u8(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u8>>, ElasticAllocError> {
        Ok(Box::new(ElasticVec::new(capacity, initial_committed)?))
    }

    fn alloc_u16(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<u16>>, ElasticAllocError> {
        Ok(Box::new(ElasticVec::new(capacity, initial_committed)?))
    }

    fn alloc_f32(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<f32>>, ElasticAllocError> {
        Ok(Box::new(ElasticVec::new(capacity, initial_committed)?))
    }

    fn alloc_bool(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<bool>>, ElasticAllocError> {
        Ok(Box::new(ElasticVec::new(capacity, initial_committed)?))
    }

    fn alloc_mrope(
        &self,
        capacity: usize,
        initial_committed: usize,
    ) -> Result<Box<dyn ElasticSlice<MropePosition>>, ElasticAllocError> {
        Ok(Box::new(ElasticVec::new(capacity, initial_committed)?))
    }
}

fn validate_initial(capacity: usize, initial_committed: usize) -> Result<(), ElasticAllocError> {
    if initial_committed > capacity {
        return Err(ElasticAllocError::OutOfRange {
            target: initial_committed,
            capacity,
        });
    }
    Ok(())
}

/// An empty zero-capacity elastic slice, infallibly: nothing is reserved, nothing is
/// committed, and any commit beyond zero elements fails.
#[must_use]
pub fn empty_slice<T: Copy + Default + fmt::Debug + Send + Sync + 'static>()
-> Box<dyn ElasticSlice<T>> {
    Box::new(ElasticVec {
        data: Vec::new(),
        capacity: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type R = Result<(), Box<dyn std::error::Error>>;

    fn check_commit_shrink_recommit<A: ElasticAllocator>(allocator: &A) -> R {
        let mut slice = allocator.alloc_f32(16, 0)?;
        assert_eq!(slice.capacity(), 16);
        // The eager allocator commits the whole reservation up front; start both variants
        // from an empty committed window so the growth and release paths run identically.
        slice.shrink_to(0)?;
        assert_eq!(slice.committed_len(), 0);
        assert_eq!(slice.as_slice(), &[0.0_f32; 0]);

        slice.commit_to(4)?;
        assert_eq!(slice.committed_len(), 4);
        assert_eq!(slice.as_slice(), &[0.0_f32; 4]);
        slice.as_mut_slice()[1] = 2.5;

        // Idempotent below the committed length.
        slice.commit_to(2)?;
        assert_eq!(slice.committed_len(), 4);
        assert_eq!(slice.as_slice()[1], 2.5);

        // Out of capacity refuses without mutating.
        assert_eq!(
            slice.commit_to(17),
            Err(ElasticAllocError::OutOfRange {
                target: 17,
                capacity: 16
            })
        );
        assert_eq!(slice.committed_len(), 4);

        slice.shrink_to(2)?;
        assert_eq!(slice.committed_len(), 2);
        assert_eq!(slice.as_slice(), &[0.0_f32, 2.5]);

        // Re-commit observes clean zeroes in the discarded span.
        slice.commit_to(6)?;
        assert_eq!(&slice.as_slice()[2..], &[0.0_f32; 4]);
        assert_eq!(slice.as_slice()[1], 2.5);

        // Shrinking past the committed length refuses.
        assert_eq!(
            slice.shrink_to(7),
            Err(ElasticAllocError::OutOfRange {
                target: 7,
                capacity: 6
            })
        );
        assert_eq!(slice.committed_len(), 6);
        Ok(())
    }

    #[test]
    fn eager_allocator_commits_everything_and_zeroes_on_shrink() -> R {
        check_commit_shrink_recommit(&EagerHeapAllocator)?;
        let slice = EagerHeapAllocator.alloc_u16(8, 0)?;
        // Eager backing is the whole reservation whether or not anything is committed.
        assert_eq!(slice.reserved_bytes(), 16);
        assert_eq!(slice.committed_bytes(), 16);
        Ok(())
    }

    #[test]
    fn elastic_heap_allocator_commits_on_demand_and_releases_on_shrink() -> R {
        check_commit_shrink_recommit(&ElasticHeapAllocator)?;
        let mut slice = ElasticHeapAllocator.alloc_bool(64, 0)?;
        assert_eq!(slice.committed_bytes(), 0);
        assert_eq!(slice.reserved_bytes(), 64);
        slice.commit_to(64)?;
        assert_eq!(slice.committed_bytes(), 64);
        assert!(slice.as_slice().iter().all(|b| !*b));
        slice.as_mut_slice()[63] = true;
        slice.shrink_to(0)?;
        assert_eq!(slice.committed_bytes(), 0);
        slice.commit_to(64)?;
        assert!(slice.as_slice().iter().all(|b| !*b));
        Ok(())
    }

    #[test]
    fn initial_committed_above_capacity_is_refused() -> R {
        assert_eq!(
            EagerHeapAllocator.alloc_u8(4, 5).err(),
            Some(ElasticAllocError::OutOfRange {
                target: 5,
                capacity: 4
            })
        );
        assert_eq!(
            ElasticHeapAllocator.alloc_u8(4, 5).err(),
            Some(ElasticAllocError::OutOfRange {
                target: 5,
                capacity: 4
            })
        );
        Ok(())
    }

    #[test]
    fn zero_capacity_slices_stay_usable() -> R {
        for alloc in [
            &EagerHeapAllocator as &dyn ElasticAllocator,
            &ElasticHeapAllocator,
        ] {
            let mut slice = alloc.alloc_f32(0, 0)?;
            assert_eq!(slice.capacity(), 0);
            assert_eq!(slice.committed_bytes(), 0);
            assert_eq!(
                slice.commit_to(1).err(),
                Some(ElasticAllocError::OutOfRange {
                    target: 1,
                    capacity: 0
                })
            );
            slice.shrink_to(0)?;
        }
        Ok(())
    }

    #[test]
    fn boxed_slices_deep_copy_capacity_and_committed_length() -> R {
        let mut slice: Box<dyn ElasticSlice<u16>> = ElasticHeapAllocator.alloc_u16(8, 8)?;
        slice.as_mut_slice()[3] = 7;
        let mut copy = slice.clone_box()?;
        assert_eq!(copy.capacity(), 8);
        assert_eq!(copy.committed_len(), 8);
        assert_eq!(copy.as_slice()[3], 7);
        copy.as_mut_slice()[3] = 9;
        assert_eq!(slice.as_slice()[3], 7, "clone is a deep copy");
        Ok(())
    }

    #[test]
    fn mrope_positions_commit_as_text_zero() -> R {
        let mut slice = ElasticHeapAllocator.alloc_mrope(4, 0)?;
        slice.commit_to(4)?;
        assert!(
            slice
                .as_slice()
                .iter()
                .all(|p| *p == MropePosition::text(0))
        );
        slice.as_mut_slice()[2] = MropePosition::grid(1, 2, 3);
        assert_eq!(slice.as_slice()[2].axes(), [1, 2, 3]);
        Ok(())
    }

    #[test]
    fn eager_slice_shrink_zeroes_released_tail_before_recommit() -> R {
        let mut slice = EagerHeapAllocator.alloc_u16(4, 4)?;
        slice.as_mut_slice().copy_from_slice(&[11, 22, 33, 44]);
        slice.shrink_to(2)?;
        assert_eq!(slice.as_slice(), &[11, 22]);
        slice.commit_to(4)?;
        assert_eq!(
            slice.as_slice(),
            &[11, 22, 0, 0],
            "re-committed elements on EagerSlice must read back zeroed"
        );
        Ok(())
    }
}
