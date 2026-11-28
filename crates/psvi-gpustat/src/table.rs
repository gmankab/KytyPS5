//! Tiny CSV / TSV helpers (no quoting needed: all fields are numbers or hex ids).

use std::collections::HashMap;

use crate::error::{GpustatError, Result};

/// A parsed delimited table: header and rows.
#[derive(Clone, Debug, Default)]
pub struct Table {
    /// Column names.
    pub header: Vec<String>,
    /// Rows of fields.
    pub rows: Vec<Vec<String>>,
    col: HashMap<String, usize>,
}

impl Table {
    /// Parses text with the given delimiter; the first line is the header.
    pub fn parse(text: &str, delim: char) -> Result<Table> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header: Vec<String> = lines
            .next()
            .ok_or_else(|| GpustatError::Parse("empty table".into()))?
            .split(delim)
            .map(|s| s.trim().to_string())
            .collect();
        let col = header
            .iter()
            .enumerate()
            .map(|(i, h)| (h.clone(), i))
            .collect();
        let rows = lines
            .map(|l| l.split(delim).map(|s| s.trim().to_string()).collect())
            .collect();
        Ok(Table { header, rows, col })
    }

    /// Reads a file.
    pub fn read(path: &std::path::Path, delim: char) -> Result<Table> {
        Table::parse(&std::fs::read_to_string(path)?, delim)
    }

    /// Column index.
    pub fn idx(&self, name: &str) -> Result<usize> {
        self.col
            .get(name)
            .copied()
            .ok_or_else(|| GpustatError::Parse(format!("no column {name}")))
    }

    /// Field as string ("" when the row is short).
    pub fn get<'a>(&self, row: &'a [String], name: &str) -> &'a str {
        self.col
            .get(name)
            .and_then(|&i| row.get(i))
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Field as f64 (0 when missing / not a number).
    pub fn num(&self, row: &[String], name: &str) -> f64 {
        self.get(row, name).parse().unwrap_or(0.0)
    }
}

/// Percentile (nearest rank) of a sorted slice.
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let r = ((p / 100.0) * (sorted.len() as f64 - 1.0)).round() as usize;
    sorted[r.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_percentile() {
        let t = Table::parse("a,b\n1,2\n3,x\n", ',').unwrap();
        assert_eq!(t.rows.len(), 2);
        assert_eq!(t.num(&t.rows[0], "b"), 2.0);
        assert_eq!(t.num(&t.rows[1], "b"), 0.0);
        assert!(t.idx("c").is_err());
        assert_eq!(percentile(&[1.0, 2.0, 3.0], 50.0), 2.0);
        assert_eq!(percentile(&[], 50.0), 0.0);
    }
}
