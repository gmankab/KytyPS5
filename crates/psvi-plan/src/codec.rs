//! Compact binary form of the stage input and output (postcard behind a small header), so the
//! stage can be replayed alone (`--stage plan`).

use crate::PlanError;
use crate::model::PlanInput;
use crate::plan::Plan;
use serde::{Serialize, de::DeserializeOwned};

pub const INPUT_MAGIC: [u8; 8] = *b"PSVIPLI\0";
pub const PLAN_MAGIC: [u8; 8] = *b"PSVIPLO\0";
pub const VERSION: u32 = 2;

fn encode<T: Serialize>(magic: [u8; 8], v: &T) -> Result<Vec<u8>, PlanError> {
    let mut out = Vec::with_capacity(1 << 16);
    out.extend_from_slice(&magic);
    out.extend_from_slice(&VERSION.to_le_bytes());
    let body = postcard::to_stdvec(v)?;
    out.extend_from_slice(&body);
    Ok(out)
}

fn decode<T: DeserializeOwned>(magic: [u8; 8], bytes: &[u8]) -> Result<T, PlanError> {
    if bytes.len() < 12 || bytes[..8] != magic {
        return Err(PlanError::BadHeader);
    }
    let v = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if v != VERSION {
        return Err(PlanError::Version(v));
    }
    Ok(postcard::from_bytes(&bytes[12..])?)
}

pub fn encode_input(i: &PlanInput) -> Result<Vec<u8>, PlanError> {
    encode(INPUT_MAGIC, i)
}

pub fn decode_input(b: &[u8]) -> Result<PlanInput, PlanError> {
    decode(INPUT_MAGIC, b)
}

pub fn encode_plan(p: &Plan) -> Result<Vec<u8>, PlanError> {
    encode(PLAN_MAGIC, p)
}

pub fn decode_plan(b: &[u8]) -> Result<Plan, PlanError> {
    decode(PLAN_MAGIC, b)
}

/// A stream file may hold several inputs (frames) in sequence: `u32` length + encoded input.
pub fn encode_stream(frames: &[PlanInput]) -> Result<Vec<u8>, PlanError> {
    let mut out = Vec::new();
    for f in frames {
        let e = encode_input(f)?;
        out.extend_from_slice(&(e.len() as u32).to_le_bytes());
        out.extend_from_slice(&e);
    }
    Ok(out)
}

pub fn decode_stream(mut b: &[u8]) -> Result<Vec<PlanInput>, PlanError> {
    let mut v = Vec::new();
    while !b.is_empty() {
        if b.len() < 4 {
            return Err(PlanError::BadHeader);
        }
        let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let body = b.get(4..4 + n).ok_or(PlanError::BadHeader)?;
        v.push(decode_input(body)?);
        b = &b[4 + n..];
    }
    Ok(v)
}
