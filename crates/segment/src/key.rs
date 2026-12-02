//! Document keys as a segment hands them out: held inline when short, so a batch of keys read
//! from a segment allocates only for the long ones.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use core::ops::Deref;

/// The longest key held inline.
const INLINE: usize = 30;

/// A document key read from a segment.
#[derive(Clone)]
pub struct Key(Repr);

#[derive(Clone)]
enum Repr {
    Inline { len: u8, bytes: [u8; INLINE] },
    Heap(Vec<u8>),
}

impl Key {
    /// A copy of `bytes`.
    pub(crate) fn copied(bytes: &[u8]) -> Self {
        let mut inline = [0u8; INLINE];
        match (inline.get_mut(..bytes.len()), u8::try_from(bytes.len())) {
            (Some(prefix), Ok(len)) => {
                for (slot, &byte) in prefix.iter_mut().zip(bytes) {
                    *slot = byte;
                }
                Self(Repr::Inline { len, bytes: inline })
            }
            _ => Self(Repr::Heap(bytes.to_vec())),
        }
    }

    /// The key's bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.0 {
            Repr::Inline { len, bytes } => bytes.get(..usize::from(*len)).unwrap_or_default(),
            Repr::Heap(bytes) => bytes,
        }
    }
}

impl Default for Key {
    fn default() -> Self {
        Self::copied(&[])
    }
}

impl Deref for Key {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for Key {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for Key {}

impl PartialEq<[u8]> for Key {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_bytes() == other
    }
}

impl PartialEq<&[u8]> for Key {
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_bytes() == *other
    }
}

impl PartialEq<Vec<u8>> for Key {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_bytes() == other.as_slice()
    }
}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl core::fmt::Debug for Key {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Key").field(&self.as_bytes()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn keys_hold_their_bytes_inline_or_not() {
        for len in [0, 1, 8, INLINE, INLINE + 1, 300] {
            let bytes: Vec<u8> = (0..len).map(|n| u8::try_from(n % 251).unwrap()).collect();
            let key = Key::copied(&bytes);
            assert_eq!(key.as_bytes(), bytes.as_slice());
            assert_eq!(&*key, key.as_ref());
            assert_eq!(key.clone(), key);
        }
        assert!(Key::copied(&[1, 2]) < Key::copied(&[1, 3]));
        assert!(Key::copied(&[1; 40]) > Key::copied(&[1; 39]));
        assert_eq!(Key::default().as_bytes().len(), 0);
        assert_eq!(Key::copied(&[4, 5]), [4u8, 5].as_slice());
        assert_eq!(Key::copied(&[4, 5]), vec![4u8, 5]);
        assert_eq!(alloc::format!("{:?}", Key::copied(&[7])), "Key([7])");
        let mut set = alloc::collections::BTreeSet::new();
        assert!(set.insert(Key::copied(&[9; 31])));
        assert!(!set.insert(Key::copied(&[9; 31])));
    }

    /// Collects what a value feeds a hasher.
    #[derive(Default)]
    struct Fed(Vec<u8>);

    impl Hasher for Fed {
        fn finish(&self) -> u64 {
            0
        }

        fn write(&mut self, bytes: &[u8]) {
            self.0.extend_from_slice(bytes);
        }
    }

    #[test]
    fn keys_equal_and_hash_as_their_bytes() {
        let key = Key::copied(&[4, 5]);
        assert_eq!(key, *[4u8, 5].as_slice());
        assert_ne!(key, *[4u8, 6].as_slice());
        assert_ne!(key, [4u8].as_slice());
        assert_ne!(key, vec![5u8]);
        assert_ne!(key, Key::copied(&[4]));
        let (mut by_key, mut by_bytes) = (Fed::default(), Fed::default());
        key.hash(&mut by_key);
        [4u8, 5].as_slice().hash(&mut by_bytes);
        assert_eq!(by_key.0, by_bytes.0);
        assert!(by_key.0.ends_with(&[4, 5]));
    }
}
