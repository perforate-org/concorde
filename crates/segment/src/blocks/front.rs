//! Front coding of a block of strictly increasing keys: each key is written as the length it
//! shares with the key before it and the bytes after that.

use crate::bytes::{Cursor, put_bytes, put_len};
use crate::error::CorruptSegment;
use alloc::vec::Vec;

/// Appends `key` front-coded against `previous`, the key before it in its block (empty for the
/// first).
pub(crate) fn put_front_coded(out: &mut Vec<u8>, previous: &[u8], key: &[u8]) {
    let shared = shared_prefix(previous, key);
    put_len(out, shared);
    put_bytes(out, key.get(shared..).unwrap_or_default());
}

/// The bytes `a` and `b` start with in common.
fn shared_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Decodes the keys of one block in order, checking that the first is the one the block's index
/// entry names (when it names one) and that each later one is greater than the one before it.
#[derive(Debug)]
pub(crate) struct FrontCoded<'a> {
    first: Option<&'a [u8]>,
    key: Vec<u8>,
    decoded: usize,
}

impl<'a> FrontCoded<'a> {
    /// A decoder for a block whose index entry names `first` as its first key.
    pub(crate) const fn new(first: &'a [u8]) -> Self {
        Self {
            first: Some(first),
            key: Vec::new(),
            decoded: 0,
        }
    }

    /// A decoder starting mid-block at a key written whole, which no index entry names.
    pub(crate) const fn restart() -> Self {
        Self {
            first: None,
            key: Vec::new(),
            decoded: 0,
        }
    }

    /// The key read last, `None` before the first.
    pub(crate) fn current(&self) -> Option<&[u8]> {
        (self.decoded > 0).then_some(self.key.as_slice())
    }

    /// Reads the next key from `cursor`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Order`] when it shares more than the previous key has or is out of
    /// order, and the cursor's error when the bytes run out.
    pub(crate) fn next_key(&mut self, cursor: &mut Cursor<'_>) -> Result<&[u8], CorruptSegment> {
        let shared = cursor.len()?;
        let suffix = cursor.bytes()?;
        // What the previous key has after the shared part; the first key starts from nothing.
        let replaced = self.key.get(shared..).ok_or(CorruptSegment::Order)?;
        let ordered = if self.decoded == 0 {
            self.first.is_none_or(|first| suffix == first)
        } else {
            // Keys share as much as they can, so the first bytes mostly decide.
            let order = match (suffix.first(), replaced.first()) {
                (Some(next), Some(previous)) if next != previous => next.cmp(previous),
                _ => suffix.cmp(replaced),
            };
            order.is_gt()
        };
        if !ordered {
            return Err(CorruptSegment::Order);
        }
        self.key.truncate(shared);
        self.key.extend_from_slice(suffix);
        self.decoded = self.decoded.saturating_add(1);
        Ok(&self.key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(keys: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut previous: &[u8] = &[];
        for key in keys {
            put_front_coded(&mut out, previous, key);
            previous = key;
        }
        out
    }

    #[test]
    fn prefixes_are_shared_up_to_the_first_difference() {
        assert_eq!(shared_prefix(b"abcd", b"abxd"), 2);
        assert_eq!(shared_prefix(b"ab", b"abc"), 2);
        assert_eq!(shared_prefix(b"", b"abc"), 0);
        assert_eq!(block(&[b"ab", b"abc"]), [0, 2, b'a', b'b', 2, 1, b'c']);
    }

    #[test]
    fn keys_decode_in_order() {
        let keys: [&[u8]; 4] = [b"a", b"ab", b"abd", b"b"];
        let bytes = block(&keys);
        let mut cursor = Cursor::new(&bytes);
        let mut decoder = FrontCoded::new(b"a");
        for key in keys {
            assert_eq!(decoder.next_key(&mut cursor).unwrap(), key);
        }
        assert_eq!(cursor.finish(), Ok(()));
    }

    #[test]
    fn misordered_or_misnamed_keys_are_errors() {
        let decode = |first: &'static [u8], bytes: &[u8]| {
            let mut cursor = Cursor::new(bytes);
            let mut decoder = FrontCoded::new(first);
            let _first = decoder.next_key(&mut cursor)?;
            decoder.next_key(&mut cursor).map(<[u8]>::to_vec)
        };
        // Repeated, decreasing, or a first key other than the index's.
        assert_eq!(
            decode(b"b", &block(&[b"b", b"b"])),
            Err(CorruptSegment::Order)
        );
        assert_eq!(
            decode(b"b", &block(&[b"b", b"a"])),
            Err(CorruptSegment::Order)
        );
        assert_eq!(
            decode(b"a", &block(&[b"b", b"c"])),
            Err(CorruptSegment::Order)
        );
        // Sharing more than the previous key has.
        assert_eq!(
            decode(b"a", &[0, 1, b'a', 2, 1, b'b']),
            Err(CorruptSegment::Order)
        );
        assert_eq!(decode(b"a", &block(&[b"a", b"ab"])), Ok(b"ab".to_vec()));
        // Sharing less than it could still orders by the whole suffix.
        assert_eq!(
            decode(b"ab", &[0, 2, b'a', b'b', 0, 2, b'a', b'c']),
            Ok(b"ac".to_vec())
        );
        assert_eq!(
            decode(b"ac", &[0, 2, b'a', b'c', 0, 2, b'a', b'b']),
            Err(CorruptSegment::Order)
        );
    }
}
