//! selection.rs --- fuzz target for the selection language and the spatial picks: any bytes
//! parse, rewrite as v1 text, check label dependence and resolve against a show-like universe,
//! a set-like one and a cast-like one, or fail with an error; any listed IDs check or fail; and
//! the distance and near pick read any eight-byte numbers without a panic

#![no_main]

use e8s_core::base::text::StdText;
use e8s_core::cast::evaluate::select;
use e8s_core::cast::grammar::parse_selector;
use e8s_core::cast::normalize::{is_label_dependent, normalize_v1_selector};
use e8s_core::cast::picks::{distance, near};
use e8s_core::cast::universe::{CastTable, NamedIds, SpotRow, Universe};
use libfuzzer_sys::fuzz_target;

const F64_BYTES: usize = 8;
const GROUPS: [(&str, &str); 3] = [("trumpets", "T"), ("tubas", "TB"), ("flags", "flag-")];
const TAGS: [&str; 2] = ["soloist", "leader"];
const SPOTS_PER_GROUP: usize = 6;
const SHAPES: [&str; 2] = ["circle", "rectangle"];

fn spot_ids() -> Vec<Vec<u8>> {
    GROUPS
        .iter()
        .flat_map(|(_, prefix)| (1..=SPOTS_PER_GROUP).map(move |n| format!("{prefix}{n}")))
        .map(String::into_bytes)
        .collect()
}

/// Builds the fuzz cast: three groups of six spots, tags on two of every three, both shapes.
fn cast_table() -> CastTable {
    let mut spots = Vec::new();
    for (key, prefix) in GROUPS {
        for n in 1..=SPOTS_PER_GROUP {
            let tags = if n % 3 == 0 {
                Vec::new()
            } else {
                vec![TAGS[n % 2].as_bytes().to_vec()]
            };
            spots.push(SpotRow {
                id: format!("{prefix}{n}").into_bytes(),
                group: key.as_bytes().to_vec(),
                tags,
                shape: SHAPES[n % 2].as_bytes().to_vec(),
            });
        }
    }
    CastTable {
        groups: GROUPS
            .iter()
            .map(|(key, _)| key.as_bytes().to_vec())
            .collect(),
        spots,
        selections: vec![(b"front".to_vec(), vec![b"T2".to_vec(), b"ghost".to_vec()])],
    }
}

/// Lists the forms: one in member order and one naming a spot outside the cast.
fn forms() -> NamedIds {
    vec![
        (b"arc1".to_vec(), vec![b"T3".to_vec(), b"T1".to_vec()]),
        (b"line".to_vec(), vec![b"ghost".to_vec(), b"TB2".to_vec()]),
    ]
}

fn numbers(data: &[u8]) -> Vec<f64> {
    data.chunks_exact(F64_BYTES)
        .map(|chunk| {
            let mut bytes = [0; F64_BYTES];
            bytes.copy_from_slice(chunk);
            f64::from_le_bytes(bytes)
        })
        .collect()
}

fn pick(data: &[u8]) {
    let values = numbers(data);
    let points: Vec<[f64; 2]> = values
        .chunks_exact(2)
        .map(|pair| [pair[0], pair[1]])
        .collect();
    let (Some(&center), Some(&radius)) = (points.first(), values.last()) else {
        return;
    };
    for &point in &points {
        let _ = distance(point, center);
    }
    let _ = near(&points, center, radius);
}

fuzz_target!(|data: &[u8]| {
    let table = cast_table();
    let built = [
        Universe::new("show".to_owned(), spot_ids(), Some(&table), Some(forms())),
        Universe::new("set".to_owned(), spot_ids(), None, Some(forms())),
        Universe::new("cast".to_owned(), spot_ids(), Some(&table), None),
    ];
    let universes: Vec<Universe> = built.into_iter().flatten().collect();
    let _ = parse_selector(&StdText, data);
    let _ = normalize_v1_selector(&StdText, data);
    let _ = is_label_dependent(&StdText, data);
    for universe in &universes {
        let _ = select(&StdText, universe, data);
        let listed: Vec<&[u8]> = data.split(|&byte| byte == b',').collect();
        let _ = universe.check_ids(&StdText, &listed);
    }
    pick(data);
});
