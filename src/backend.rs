//! The backend seam: what a real MFlashKV link implements, plus a local file
//! backend so the rest of the crate runs without the hardware.

use crate::sys::{BLOCK_BYTES, IoStatus, Operation, Page};
use std::fs::OpenOptions;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

/// One 4 KiB request and its caller-owned payload (the Rust stand-in for the
/// device `address` in [`crate::IoRequest`]). `request.address` must equal
/// `data`'s pointer for the life of the borrow — the borrow itself makes the
/// page immovable, and the backends debug-assert it at submit.
pub struct BlockReq<'a> {
    pub request: crate::IoRequest,
    pub data: &'a mut Page,
}

impl<'a> BlockReq<'a> {
    pub fn new(block_id: u64, data: &'a mut Page) -> Self {
        let address = data.0.as_mut_ptr() as u64;
        Self {
            request: crate::IoRequest {
                block_id,
                address,
                lkey: 0,
            },
            data,
        }
    }
}

/// Transfers a batch of 4 KiB blocks. A real MFlashKV link implements this over
/// `mflashkv::cuda::{submit_batches, finish_batches}` (or the Ascend pair); the
/// returned statuses have one entry per request, in order.
pub trait BlockBackend {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus>;
}

/// Positioned-I/O backend: the local stand-in for an MFlashKV link.
pub struct FileBackend {
    file: std::fs::File,
}

impl FileBackend {
    /// Buffered I/O.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Ok(Self { file })
    }

    /// Direct I/O (`O_DIRECT`): 4 KiB-aligned pages straight to the device, the
    /// same constraints an MFlashKV link has.
    pub fn create_direct(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Ok(Self { file })
    }
}

impl BlockBackend for FileBackend {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        batch
            .iter_mut()
            .map(|req| {
                debug_assert_eq!(
                    req.request.address,
                    req.data.0.as_ptr() as u64,
                    "IoRequest.address must track its Page"
                );
                let off = req.request.block_id * BLOCK_BYTES as u64;
                let res = match op {
                    Operation::Read => self.file.read_exact_at(&mut req.data.0, off),
                    Operation::Write => self.file.write_all_at(&req.data.0, off),
                };
                IoStatus {
                    code: match res {
                        Ok(()) => crate::IoCode::Success as u32,
                        Err(_) => crate::IoCode::TransportError as u32,
                    },
                    ..IoStatus::default()
                }
            })
            .collect()
    }
}
