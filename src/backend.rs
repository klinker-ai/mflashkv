//! The backend seam: what a real MFlashKV link implements, plus a local file
//! backend so the rest of the crate runs without the hardware.

use crate::sys::{BLOCK_BYTES, IoStatus, Operation};
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// One 4 KiB request and its caller-owned payload (the Rust stand-in for the
/// device `address` in [`crate::IoRequest`]).
pub struct BlockReq<'a> {
    pub request: crate::IoRequest,
    pub data: &'a mut [u8; BLOCK_BYTES],
}

impl<'a> BlockReq<'a> {
    pub fn new(block_id: u64, data: &'a mut [u8; BLOCK_BYTES]) -> Self {
        let address = data.as_mut_ptr() as u64;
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
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Ok(Self { file })
    }
}

impl BlockBackend for FileBackend {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        batch
            .iter_mut()
            .map(|req| {
                let off = req.request.block_id * BLOCK_BYTES as u64;
                let res = match op {
                    Operation::Read => self.file.read_exact_at(req.data, off),
                    Operation::Write => self.file.write_all_at(req.data, off),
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
