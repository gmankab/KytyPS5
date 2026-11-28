//! Destination component selects (`DST_SEL_X..W`, 3 bits each) and colour component mappings.

use serde::{Deserialize, Serialize};

/// One component select of a V#/T#.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum CompSel {
    Zero,
    One,
    R,
    G,
    B,
    A,
    /// Reserved encodings 2 and 3.
    Reserved(u8),
}

impl CompSel {
    pub fn from_raw(v: u32) -> Self {
        match v & 7 {
            0 => Self::Zero,
            1 => Self::One,
            4 => Self::R,
            5 => Self::G,
            6 => Self::B,
            7 => Self::A,
            r => Self::Reserved(r as u8),
        }
    }

    pub fn raw(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::R => 4,
            Self::G => 5,
            Self::B => 6,
            Self::A => 7,
            Self::Reserved(r) => r,
        }
    }
}

/// The four selects of a descriptor, decoded from the 12-bit field.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Swizzle(pub [CompSel; 4]);

impl Swizzle {
    pub const IDENTITY: Self = Self([CompSel::R, CompSel::G, CompSel::B, CompSel::A]);

    pub fn from_raw(v12: u32) -> Self {
        Self([
            CompSel::from_raw(v12),
            CompSel::from_raw(v12 >> 3),
            CompSel::from_raw(v12 >> 6),
            CompSel::from_raw(v12 >> 9),
        ])
    }

    pub fn raw(self) -> u32 {
        self.0
            .iter()
            .enumerate()
            .map(|(i, c)| u32::from(c.raw()) << (3 * i))
            .sum()
    }

    pub fn is_valid(self) -> bool {
        self.0.iter().all(|c| !matches!(c, CompSel::Reserved(_)))
    }
}

/// Selects the logical component written to / read from each physical host component, two bits
/// per component (KytyPS5 `ColorComponentMapping`). `0xe4` is the identity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ComponentMapping(pub u8);

impl ComponentMapping {
    pub const RGBA: Self = Self(0xe4);
    pub const GR: Self = Self(0xe1);
    pub const RABG: Self = Self(0x6c);
    pub const RGAB: Self = Self(0xb4);
    pub const BGRA: Self = Self(0xc6);
    pub const ABGR: Self = Self(0x1b);
    pub const AGBA: Self = Self(0x27);
    pub const ARBG: Self = Self(0x63);
    pub const AGBR: Self = Self(0x87);
    pub const ARGB: Self = Self(0x93);

    pub fn map(self, c: u32) -> u32 {
        if c < 4 {
            (u32::from(self.0) >> (c * 2)) & 3
        } else {
            c
        }
    }

    /// `self` selects an intermediate component, `next` the final one.
    pub fn then(self, next: Self) -> Self {
        let mut r = 0u8;
        for c in 0..4u32 {
            r |= (next.map(self.map(c)) as u8) << (c * 2);
        }
        Self(r)
    }

    pub fn is_identity(self) -> bool {
        self == Self::RGBA
    }
}

/// Vulkan component swizzle of an image view (as `ash::vk::ComponentSwizzle` raw values:
/// 0 identity, 1 zero, 2 one, 3 R, 4 G, 5 B, 6 A).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ViewSwizzle(pub [u8; 4]);

impl ViewSwizzle {
    pub fn to_vk(self) -> ash::vk::ComponentMapping {
        let c = |v: u8| ash::vk::ComponentSwizzle::from_raw(i32::from(v));
        ash::vk::ComponentMapping {
            r: c(self.0[0]),
            g: c(self.0[1]),
            b: c(self.0[2]),
            a: c(self.0[3]),
        }
    }
}

/// The view swizzle that reads guest component selects `sel` from a host image whose physical
/// components hold logical ones per `host_to_storage` (KytyPS5 `TextureGetComponentMapping`).
/// `None` for reserved selects.
pub fn view_swizzle(sel: Swizzle, host_to_storage: ComponentMapping) -> Option<ViewSwizzle> {
    const R: u8 = 3;
    let mut storage = [0u8; 4];
    for host in 0..4u32 {
        storage[host_to_storage.map(host) as usize] = R + host as u8;
    }
    let mut out = [0u8; 4];
    for (o, c) in out.iter_mut().zip(sel.0) {
        *o = match c {
            CompSel::Zero => 1,
            CompSel::One => 2,
            CompSel::R => storage[0],
            CompSel::G => storage[1],
            CompSel::B => storage[2],
            CompSel::A => storage[3],
            CompSel::Reserved(_) => return None,
        };
    }
    Some(ViewSwizzle(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_round_trip() {
        for v in 0..4096u32 {
            assert_eq!(Swizzle::from_raw(v).raw(), v);
        }
        assert_eq!(Swizzle::from_raw(0xFAC), Swizzle::IDENTITY);
    }

    #[test]
    fn mapping_compose() {
        assert_eq!(
            ComponentMapping::RGBA.then(ComponentMapping::BGRA),
            ComponentMapping::BGRA
        );
        assert_eq!(
            ComponentMapping::BGRA.then(ComponentMapping::BGRA),
            ComponentMapping::RGBA
        );
        assert_eq!(ComponentMapping::ABGR.map(0), 3);
    }

    #[test]
    fn bgra_view() {
        // Image stored as B8G8R8A8 for a guest RGBA format: logical R is in host B.
        let v = view_swizzle(Swizzle::IDENTITY, ComponentMapping::BGRA).unwrap();
        assert_eq!(v.0, [5, 4, 3, 6]);
        let v = view_swizzle(Swizzle::IDENTITY, ComponentMapping::RGBA).unwrap();
        assert_eq!(v.0, [3, 4, 5, 6]);
    }
}
