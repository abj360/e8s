# ADR 0028: Phase 5 adds building blocks, not media output

- Status: Accepted (2026-12-04)
- Date: 2026-12-04
- Deciders: the maintainer (abj360)

## Context

The upgrade plan (written 2026-11-13) lists eight capabilities for Phase 5, release v0.7.0:
versioned venue templates, Unicode PDF, dot books and chart booklets, video and animation
formats with overlays, tempo-map import, geometry additions with SVG export, selection grammar
additions, and notes anchored to counts, forms and zones. It also lists a marching
`PositionLanguage` ("2 outside the 35").

ADR 0021 then narrowed the library to space and time: positions, motion, timing and the show
model, with the checks, storage and migrations that serve them. Apps render, print, publish and
keep notes. v0.4.0 removed `e8s.export` and `e8s.notes` on that rule. Half of the Phase 5 list
is presentation or notes, so the list and the scope rule now disagree.

The library also serves more than football fields: the sheet templates already cover NFHS, NCAA
and NFL fields and a gym floor, and Phase 5 adds soccer, basketball, indoor floors, parades,
arenas and thrust stages. Output written in one venue's vocabulary does not carry over.

## Decision

1. **Rule.** The library keeps what every app must compute the same way: positions, motion,
   timing, geometry, IDs and the checks on them. Apps keep how results look and how they are
   delivered: file formats, page layout, styling, media encoders and user-written content.
2. **Phase 5 items.**

   | Item                              | In the library                                                                                                                                                                                           | In the apps                                         |
   | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
   | Venue templates                   | All of it, as versioned data                                                                                                                                                                             | Nothing                                             |
   | Unicode PDF                       | A field drawing primitive: the sheet's lines, shapes and label positions in meters, so every app draws the same field. The font registry and glyph outlines already in the library stay.                 | PDF bytes, page layout, font embedding, compression |
   | Dot books and chart booklets      | A per-performer data model: for each set, the position in meters, the nearest sheet markings, the counts to move, the step size and the direction, built on `coordinate_table` and `describe_transition` | Page layout, paging, printing                       |
   | Video, GIF and animated SVG       | `frames` (already in the library) plus per-frame facing and overlay data, such as the count label of each frame                                                                                          | Encoding, styling                                   |
   | Tempo-map import (MusicXML, MIDI) | All of it: parsing into a `Timeline` (tempo, holds, markers), as an optional extra                                                                                                                       | Nothing                                             |
   | Intersections, fillets, hulls     | All of it                                                                                                                                                                                                | Nothing                                             |
   | SVG export of shapes              | Shape to SVG path data (the `d` string), the inverse of the existing `svg_outline` parser                                                                                                                | Full SVG documents with styling                     |
   | Selection grammar additions       | All of it                                                                                                                                                                                                | Nothing                                             |
   | Notes on counts, forms and zones  | The anchor model: `Anchor` (a count, a form ID or a sheet area), resolving it, checking it, and rewriting it when IDs are renamed                                                                        | Note text, authors, threads and display             |

3. **No marching vocabulary.** Dot sheets describe positions in meters and by the nearest
   markings of the show's own sheet, which works on every venue. Dot books worded in marching
   terms ("2 outside the 35, 4 behind the front hash") are dropped from the program, not
   deferred.
4. **Dependencies.** Phase 5 adds no PDF, image or video library to the wheel. A tempo-map
   parser is either written in the library or taken from a dependency that passes the
   commercial-platform licence check, behind an optional extra.

## Alternatives

- **Build the full Phase 5 list in the library.** Rejected: it brings back the export and notes
  code that ADR 0021 removed, with its optional dependencies and its defects, and each app still
  chooses its own layout.
- **Move every Phase 5 item to the apps.** Rejected: dot sheets, frames and anchors must match
  the engine and the ID rewriting exactly. Computing them in each app would break the rule that
  only the path engine produces positions over time.
- **Keep marching dot books for football fields only.** Rejected by the maintainer: the library
  serves many venues, and a field-specific wording would make one venue a special case in core
  output.

## Consequences

- Phase 5 adds data models and pure functions, not output formats. Each still needs a how-to
  page and scenario coverage, as the plan's exit asks.
- The Rust core can serve the same building blocks to browser apps through the wasm binding.
- Dot sheets depend on sheet markings and `markings_near`, which ADR 0022 (sheets, to be
  written) defines before v0.6.0.
- The marching `PositionLanguage` stays with the deferred packs; nothing in Phase 5 depends on
  it.
- The upgrade plan's Phase 5 paragraph is read through this ADR; the plan itself is not edited.

## Numbers

| Measure                                            | Value                                   |
| -------------------------------------------------- | --------------------------------------- |
| Phase 5 items in the plan                          | 8, plus the marching `PositionLanguage` |
| Items wholly in the library                        | 4                                       |
| Items split between library and apps               | 5                                       |
| Items wholly in the apps                           | 0                                       |
| Items dropped                                      | 1 (dot books in marching terms)         |
| Optional extras removed by ADR 0021 that come back | 0 of 5                                  |

The split count includes SVG export, which the plan lists inside the geometry additions.

## What would change our mind

- Two or more apps that need the same print or video layout: then a shared layout package,
  outside this library, would be a separate decision.
- A venue-neutral vocabulary for positions that every template can express: then dot sheets
  could carry it as data.

## References

- ADR 0021 (scope: space and time), ADR 0022 (sheets, to be written), ADR 0025 (core
  architecture), ADR 0010 (optional extras).
- `docs/upgrade-plan.md`, "Phase 5: capabilities".
- Code: `e8s/choreo/read.py` (`frames`, `coordinate_table`, `describe_transition`),
  `e8s/geo/shapes.py` (`svg_outline`), `e8s/geo/svg.py`, `e8s/sheet/`, `e8s/time/`.
