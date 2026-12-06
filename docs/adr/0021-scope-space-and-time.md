# ADR 0021: The library's scope narrows to space and time

- Status: Accepted (2026-11-22)
- Date: 2026-11-22
- Deciders: the maintainer (abj360)

## Context

The library grew outward from its core. Besides positions, motion, the count timeline and the
show model, it renders sheets and video frames, prints coordinate sheets and PDFs, formats text
and CSV tables, publishes shows with performer claims and join links, and keeps designer notes.
Measured on `main` at `8b92d66` from `e8s/_api_table.py` (577 public names):

| Package or part          | Public names | What it does                                                           |
| ------------------------ | ------------ | ---------------------------------------------------------------------- |
| `e8s.export`             | 45           | interchange, publishing, print and PDF, tables, video                  |
| `e8s.sheet`              | 44           | templates, landmarks, zones, coordinate wording, rendering, fitting    |
| `e8s.notes`              | 8            | designer notes and their anchors                                       |
| pandas results elsewhere | 5            | `Set.table`, `paths_table`, `speeds`, `energy_curve`, `phrase_profile` |

Presentation and collaboration features cost the library in three ways. They pull in the four
optional dependencies of ADR 0010 (pandas, Pillow, segno, imageio-ffmpeg). They hold 63 of the
339 open ledger defects of the default suite (appendix). And each host already decides how a show
is drawn, printed, shared and discussed, as it decides permissions (ADR 0003): two hosts rarely
want the same print layout or the same publishing flow.

## Decision

1. **Scope.** The maintainer decided on 2026-11-22 that the library keeps space and time:
   positions, motion, timing and the show model, with the checks, storage and migrations that
   serve them. Apps render, print, publish and keep notes. Names outside that scope leave the
   library on the timeline below; nothing leaves without warning first.
2. **Timeline.** Every name below warns with `DeprecatedWarning` from the release in "Warns from"
   and is gone in the release in "Gone in". Counts are taken from `e8s/_api_table.py` and the
   code at `8b92d66`, except where the row says it is an estimate.

   | Names                                                                                                                         | Count    | Warns from | Gone in  | Use instead                                                                                                |
   | ----------------------------------------------------------------------------------------------------------------------------- | -------- | ---------- | -------- | ---------------------------------------------------------------------------------------------------------- |
   | Interchange at its old path: `export_json`, `import_json`, `import_fonts`, `import_positions`                                 | 4        | `v0.4.0`   | `v0.6.0` | The same top-level names, now defined in `e8s/show/`                                                       |
   | Publishing: 15 functions and `Claim`, `Performer`, `PerformerView`, `Publication`                                             | 19       | `v0.4.0`   | `v0.6.0` | Nothing: leaves the library                                                                                |
   | Print and PDF: `chart`, `coordinate_sheet`, `coordinate_sheets`, `cue_sheet`, `to_pdf`, `escape_text` and four models         | 10       | `v0.4.0`   | `v0.6.0` | Position and transition data the app lays out (`coordinate_table`, `describe_transition`, added by v0.6.0) |
   | Tables and the format registry: eight names and `TextTable`                                                                   | 9        | `v0.4.0`   | `v0.6.0` | Arrays from `frames` (added by v0.6.0)                                                                     |
   | Video: `export_video`, `render_frame`, `video_canvas`                                                                         | 3        | `v0.4.0`   | `v0.6.0` | Nothing: apps render from `frames`                                                                         |
   | pandas results: `speeds`, `energy_curve`, `phrase_profile`, `paths_table`, `Set.table`                                        | 5        | `v0.4.0`   | `v0.6.0` | Array results under the same names                                                                         |
   | Coordinate wording: `to_coords`, `from_coords`, `coordinate_presets`, `set_coordinates`, `CoordinateSystem`, `CoordinateKind` | 6        | `v0.4.0`   | `v0.6.0` | `locate`, `at_location`, `Location` (added by v0.6.0)                                                      |
   | Landmarks and zones: 11 functions and `Landmark`, `Zone`, `ZoneKind`                                                          | 14       | `v0.4.0`   | `v0.6.0` | Sheet markings and `markings_near` (added by v0.6.0)                                                       |
   | `proscenium_stage`; `SheetCanvas`, `draw_sheet`, `render_sheet`                                                               | 4        | `v0.4.0`   | `v0.6.0` | `floor` (added by v0.6.0); nothing for rendering                                                           |
   | Other sheet names that change shape (`sheet_templates`, `get_sheet`, `customize`, `GuideLine`, `on_surface`, ...)             | up to 16 | `v0.4.0`   | `v0.6.0` | `sheets`, `sheet`, `field`, `floor`, `Marking`, `on_sheet`; ADR 0022 lists each                            |
   | `Show.coordinates`, `Show.zones`, `Spot.claimable`                                                                            | 3        | `v0.4.0`   | `v0.6.0` | Dropped by the v3 format step (ADR 0023), listed in its report                                             |
   | Notes: `Note`, `add_note`, `edit_note`, `remove_note`, `notes_for`, `notes_near`, `accept_draft`                              | 7        | `v0.4.0`   | `1.0.0`  | The `notes.json` document, handled by the app; `Anchor` moves to `e8s/show/`                               |

   How each count was taken:
   - The five `e8s.export` rows add up to its 45 public names (`e8s.export.data` 11,
     `models` 9, `pdf` 2, `positions` 1, `print_sheets` 4, `publish` 15, `video` 3). The four
     print models are `Chart`, `ChartRow`, `CoordinateSheet` and `SheetRow`; the eight table
     names are `FormatRegistry`, `as_table`, `export_frames_csv`, `formats`,
     `register_exporter`, `register_importer`, `to_csv` and `to_text`.
   - The 11 landmark and zone functions are `landmark`, `landmark_anchor`, `landmark_keys`,
     `nearest_landmarks`, `zones_at`, `line_landmark`, `point_landmark`, `add_landmark`,
     `remove_landmark`, `add_zone` and `remove_zone`.
   - The sheet rows: 6 + 14 + 4 = 24 names leave outright. Of the other 20 public `e8s.sheet`
     names, up to 16 change shape; that row is an estimate until ADR 0022 lists each name.
   - The pandas row counts the public functions and methods annotated to return a pandas
     `DataFrame` or `Series` outside `e8s.export` (`git grep -E '"pd\.(DataFrame|Series)"'`).
   - The notes row counts 7 of the 8 public `e8s.notes` names; the eighth, `Anchor`, stays
     public and moves, because comments use it (`e8s/show/models.py:364`).
   - Names marked "added by v0.6.0" do not exist yet; the release that removes the old name adds
     its replacement first.

3. **Notes leave `Show` at v0.4.0.** Today a repository stores notes as one of the show's own
   documents, `/show/notes.json` (`e8s/show/document_paths.py:42`), decoded into `Show.notes`
   (`e8s/show/models.py:103`). From format v2 (ADR 0023), `Show` has no `notes` field. The
   v1-to-v2 migration writes the notes to a `notes.json` document beside the show, with its own
   header:

   ```json
   { "format": "e8.notes", "version": 1, "show": "<id>", "notes": [] }
   ```

   Each note's anchor is written after the same migration's ID renames, so anchors name IDs that
   exist. In a repository the document sits beside the show's documents and is written by the
   first save, in the same revision as the v2 documents; a single-file export returns it as a
   second document beside the show. The deprecated `notes` functions keep it in step until
   1.0.0; after that the app owns it.

4. **Messages.** Every deprecation message says the name "leaves the library" or names its
   replacement, and names the release that removes it. Each name is a row in `DEPRECATED` in
   `e8s/_api_table.py`, and a test fails when the package version reaches a row's removal
   version (ADR 0009, decision 5).
5. **Superseded decisions.**
   - ADR 0018 (stored publications hold no join token) is superseded at v0.6.0, when the
     publishing code it governs leaves.
   - ADR 0010's extras leave with the last functions that need them: `qr` (`qr_code`), `video`
     (`export_video`), `render` (`render_sheet`, `draw_sheet`) and `tables` (the five pandas
     results, `cue_sheet`, and `to_csv`, `to_text` and `to_pdf`, which accept a pandas table).
     All four go at v0.6.0, and so does `all`, the fifth extra in `pyproject.toml`, which only
     combines the other four.
6. **Phase 2 changes.**
   - Dropped: E2 (video export failures and hangs), E3 (split `export/publish.py` and
     `export/data.py`, which leave) and F2 (hardening of sheet functions that leave).
   - Deferred to a later phase: the pure module splits A5 (`show/manage.py`), B3 (lane B's
     oversized modules, if any), C5 (`geo/curves.py`, `geo/spacing.py`), D4 (`cast/spots.py`) and
     G6 (`choreo/forms.py`, `choreo/form_text.py`), and the split part of S4 (`cast/select.py`).
     Each would add moved-name deprecation rows to code that a later phase partitions again.
   - A written exception to the project's 500-line module rule follows. At `8b92d66`, 11
     library modules are over 500 lines (`wc -l`, not counting the generated
     `e8s/__init__.py` and the `_api_table.py` list): `export/publish.py` 720, `geo/curves.py`
     597, `cast/spots.py` 589, `show/repositories.py` 585, `show/manage.py` 573,
     `export/data.py` 572, `choreo/forms.py` 571, `choreo/form_text.py` 569, `cast/select.py`
     546, `show/storage.py` 530 and `geo/spacing.py` 508. They stay over the limit until their
     code leaves (the two in `export/`) or a later phase splits them.
7. **Retired ledger IDs.** The 63 ledger IDs in the appendix test only code that leaves. Each
   stays a strict xfail until its code is deleted at v0.6.0, and is deleted with that code, never
   earlier.

## Alternatives

- **Keep every module.** Rejected: the maintainer narrowed the scope. Keeping them means fixing
  63 defects in code that every host replaces with its own presentation anyway.
- **Remove without warning at v0.4.0.** Rejected: ADR 0009 gives a renamed or removed name two
  minor releases of warnings, and v0.4.0 is the first release that can carry them.
- **Remove at v0.5.0.** Rejected: that counts two releases from a v0.3.0 deprecation that never
  happened. v0.3.0 warns about none of these names.

## Consequences

- Consumers that print, publish, render or keep notes through the library move that work into
  the app before v0.6.0 (notes before 1.0.0). v0.4.0 and v0.5.0 warn on every such call.
- The v0.4.0 release notes carry the timeline table above as a "leaving the library" section.
- Interchange (`export_json`, `import_json`, `import_fonts`, `import_positions`) stays, defined
  in `e8s/show/`; its top-level names do not change.
- At v0.6.0 the library drops all five optional extras (`qr`, `video`, `render`, `tables` and
  `all`), and the default ledger line falls by the 63 retired IDs.

## Numbers

| Measure (at `8b92d66` unless stated)                    | Value                                                                      |
| ------------------------------------------------------- | -------------------------------------------------------------------------- |
| Public names                                            | 577                                                                        |
| Names that warn from v0.4.0 and go at v0.6.0            | 77, plus up to 16 sheet names                                              |
| Of these, names that move and keep their top-level name | 4 (interchange)                                                            |
| Notes names that warn from v0.4.0 and go at 1.0.0       | 7 (`Anchor` moves)                                                         |
| Stored fields dropped by the v3 step                    | 3                                                                          |
| Optional extras removed at v0.6.0                       | 5 of 5 (`qr`, `video`, `render`, `tables`, and `all`, which combines them) |
| Phase 2 tasks dropped / deferred                        | 3 / 5, and the split part of a sixth                                       |
| Library modules over 500 lines left by the exception    | 11                                                                         |
| Open ledger IDs retired                                 | 63 of 339 in the default suite                                             |

The 77 are 45 `e8s.export` names (the 4 interchange names, which go only from their old
path), 24 sheet names, 5 pandas results and 3 stored fields.

## What would change our mind

- Two or more hosts that need the same print layout or publishing flow: then bringing that part
  back would be a separate decision.
- A sheet feature that cannot be expressed without landmarks or zones: then ADR 0022 keeps it,
  and this timeline loses that row before v0.6.0.

## References

- ADR 0003 (permissions belong to the host), ADR 0009 (deprecation policy), ADR 0010 (optional
  extras), ADR 0018 (tokenless publication links), ADR 0020 (rename), ADR 0022 (sheets, to be
  written), ADR 0023 (format versions).
- Phase 2 plan, `docs/superpowers/plans/2026-11-18-phase-2-foundations.md`: tasks A5, B3, C5,
  D4, E2, E3, F2, G6 and S4, and Appendix B (ledger IDs assigned to later phases).
- Code: `e8s/_api_table.py`, `e8s/export/`, `e8s/sheet/`, `e8s/notes/`,
  `e8s/show/models.py`, `e8s/show/document_paths.py`, `e8s/cast/models.py`.

## Appendix: retired ledger IDs

Collected at `8b92d66` with `uv run pytest -m defect --co -q` and a collection hook that reads
each `defect` marker, then a scan of every test function for zone, landmark, coordinate,
render, template and publish names. Each ID maps to one test. On 2026-11-22 every ID in the
three tables below was checked again on this branch: all 83 (63 retired, 13 fixed by a kept
task, 7 kept) are collected with `-m defect`, under the same test node and the same ID.

The "phase it was assigned to" column is the phase the Phase 2 plan assigned the ID to
(its Appendix B), before this ADR.

### Retired

#### Export (33)

| ID        | test node                                                                                                   | leaving name or module                                                          | reason                                               | phase it was assigned to |
| --------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------- | ------------------------ |
| UP-9.5-10 | `tests/unit/export/test_publish.py::test_regression_pause_cannot_reopen_a_closed_publication`               | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-11 | `tests/unit/export/test_publish.py::test_regression_republish_from_closed_does_not_go_live`                 | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-13 | `tests/unit/export/test_publish.py::test_regression_claim_spot_rejects_a_time_before_publication`           | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-15 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_a_time_before_publication`             | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-16 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_an_unknown_spot`                       | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-17 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_crew_on_a_performer_spot`              | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-18 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_an_inactive_spot`                      | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-19 | `tests/unit/export/test_publish.py::test_regression_republish_after_a_spot_rename_keeps_the_claim`          | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-20 | `tests/unit/export/test_publish.py::test_regression_notify_changes_reports_a_deleted_set`                   | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-21 | `tests/unit/export/test_publish.py::test_regression_notify_changes_reports_a_new_set`                       | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-22 | `tests/unit/export/test_publish.py::test_regression_notify_changes_reports_a_coordinate_system_change`      | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-23 | `tests/unit/export/test_publish.py::test_regression_performer_view_needs_a_live_publication`                | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-24 | `tests/unit/export/test_publish.py::test_regression_performer_view_checks_the_show_matches_the_publication` | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-25 | `tests/unit/export/test_publish.py::test_regression_performer_view_after_deletion_gives_a_performer_hint`   | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-26 | `tests/unit/export/test_publish.py::test_regression_publication_version_detects_concurrent_claims`          | `e8s.export.publish` (publish, claims, pause, reassign, performer view, notify) | tests publishing and claims, which leave the library | Phase 3                  |
| UP-9.5-31 | `tests/unit/export/test_data.py::test_regression_coordinate_sheet_csv_names_the_entity_and_performer`       | `e8s.export.data` (`to_text`, `coordinate_sheet`, CSV tables)                   | tests table formatting, which leaves the library     | Phase 5                  |
| UP-9.5-32 | `tests/unit/export/test_data.py::test_regression_to_text_drops_tabs_and_carriage_returns`                   | `e8s.export.data` (`to_text`, `coordinate_sheet`, CSV tables)                   | tests table formatting, which leaves the library     | Phase 5                  |
| UP-9.5-33 | `tests/unit/export/test_data.py::test_regression_to_text_aligns_wide_cjk_characters`                        | `e8s.export.data` (`to_text`, `coordinate_sheet`, CSV tables)                   | tests table formatting, which leaves the library     | Phase 5                  |
| UP-9.5-36 | `tests/unit/export/test_pdf.py::test_regression_wide_table_stays_on_the_page`                               | `e8s.export.pdf`                                                                | tests PDF export, which leaves the library           | Phase 5                  |
| UP-9.5-37 | `tests/unit/export/test_pdf.py::test_regression_long_title_is_clipped_to_the_page`                          | `e8s.export.pdf`                                                                | tests PDF export, which leaves the library           | Phase 5                  |
| UP-9.5-38 | `tests/unit/export/test_pdf.py::test_regression_non_latin_names_are_not_replaced_by_question_marks`         | `e8s.export.pdf`                                                                | tests PDF export, which leaves the library           | Phase 5                  |
| UP-9.5-39 | `tests/unit/export/test_print_sheets.py::test_regression_crossing_labels_tell_both_sides_apart`             | `e8s.export.print_sheets`                                                       | tests print sheets, which leave the library          | Phase 5                  |
| UP-9.5-40 | `tests/unit/export/test_print_sheets.py::test_regression_out_and_back_crossing_is_reported_twice`           | `e8s.export.print_sheets`                                                       | tests print sheets, which leave the library          | Phase 5                  |
| UP-9.5-45 | `tests/unit/export/test_video.py::test_regression_short_audio_does_not_truncate_the_video`                  | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-46 | `tests/unit/export/test_video.py::test_regression_negative_sync_offset_delays_the_audio`                    | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-47 | `tests/unit/export/test_video.py::test_regression_sync_offset_past_the_audio_raises`                        | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-48 | `tests/unit/export/test_video.py::test_regression_track_gain_is_applied`                                    | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-49 | `tests/unit/export/test_video.py::test_regression_frames_cover_the_half_open_range`                         | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-50 | `tests/unit/export/test_video.py::test_regression_adjacent_ranges_do_not_duplicate_the_boundary_frame`      | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-51 | `tests/unit/export/test_video.py::test_regression_mp4_is_faststart`                                         | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-52 | `tests/unit/export/test_video.py::test_regression_mp4_carries_bt709_colour_tags`                            | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-54 | `tests/unit/export/test_video.py::test_regression_frames_do_not_rebuild_the_cast_ids_per_spot`              | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |
| UP-9.5-57 | `tests/unit/export/test_video.py::test_regression_audio_section_limits_playback`                            | `e8s.export.video`                                                              | tests video export, which leaves the library         | Phase 5                  |

#### Sheet (17)

| ID        | test node                                                                                                    | leaving name or module                                               | reason                                                               | phase it was assigned to |
| --------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------ |
| UP-9.4-19 | `tests/unit/sheet/test_coords.py::test_regression_short_label_with_digit_round_trips_or_is_rejected`         | `sheet/coords.py` (`to_coords`, `from_coords`, `coordinate_presets`) | tests coordinate wording, which leaves the library                   | Phase 5                  |
| UP-9.4-20 | `tests/unit/sheet/test_coords.py::test_regression_colliding_direction_labels_round_trip_or_are_rejected`     | `sheet/coords.py` (`to_coords`, `from_coords`, `coordinate_presets`) | tests coordinate wording, which leaves the library                   | Phase 5                  |
| UP-9.4-21 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_negative_long_number`                    | `sheet/coords.py` (`to_coords`, `from_coords`, `coordinate_presets`) | tests coordinate wording, which leaves the library                   | Phase 5                  |
| UP-9.4-22 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_leading_dot_number`                      | `sheet/coords.py` (`to_coords`, `from_coords`, `coordinate_presets`) | tests coordinate wording, which leaves the library                   | Phase 5                  |
| UP-9.4-23 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_exponent_number`                         | `sheet/coords.py` (`to_coords`, `from_coords`, `coordinate_presets`) | tests coordinate wording, which leaves the library                   | Phase 5                  |
| UP-9.4-24 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_number_glued_to_unit`                    | `sheet/coords.py` (`to_coords`, `from_coords`, `coordinate_presets`) | tests coordinate wording, which leaves the library                   | Phase 5                  |
| UP-9.4-25 | `tests/unit/sheet/test_bounds.py::test_regression_landmark_anchor_ignores_repeated_closing_vertex`           | landmarks (`landmark_anchor`)                                        | tests landmark anchors, which leave the library                      | Phase 4                  |
| UP-9.4-26 | `tests/unit/sheet/test_bounds.py::test_regression_landmark_anchor_is_the_area_centroid`                      | landmarks (`landmark_anchor`)                                        | tests landmark anchors, which leave the library                      | Phase 4                  |
| UP-9.4-30 | `tests/unit/sheet/test_templates.py::test_regression_blank_sheets_with_different_content_get_different_refs` | sheet templates (`blank_sheet`, `customize`, `get_sheet`)            | tests the old template functions, which the new sheet model replaces | Phase 5                  |
| UP-9.4-34 | `tests/unit/sheet/test_templates.py::test_regression_customize_resize_updates_ref_and_name`                  | sheet templates (`blank_sheet`, `customize`, `get_sheet`)            | tests the old template functions, which the new sheet model replaces | Phase 5                  |
| UP-9.4-35 | `tests/unit/sheet/test_templates.py::test_regression_customize_resize_does_not_keep_items_off_the_sheet`     | zones kept by `customize` after a resize                             | tests zones, which leave the library                                 | Phase 5                  |
| UP-9.4-36 | `tests/unit/sheet/test_templates.py::test_regression_get_sheet_without_version_returns_latest_saved`         | sheet templates (`blank_sheet`, `customize`, `get_sheet`)            | tests the old template functions, which the new sheet model replaces | Phase 5                  |
| UP-9.4-39 | `tests/unit/sheet/test_render.py::test_regression_svg_is_well_formed_with_control_characters_in_names`       | `sheet/render.py` (`render_sheet`, `SheetCanvas`)                    | tests sheet rendering, which leaves the library                      | Phase 5                  |
| UP-9.4-40 | `tests/unit/sheet/test_render.py::test_regression_svg_draws_zone_holes`                                      | `sheet/render.py` (`render_sheet`, `SheetCanvas`)                    | tests sheet rendering, which leaves the library                      | Phase 5                  |
| UP-9.4-41 | `tests/unit/sheet/test_render.py::test_regression_png_draws_zone_holes`                                      | `sheet/render.py` (`render_sheet`, `SheetCanvas`)                    | tests sheet rendering, which leaves the library                      | Phase 5                  |
| UP-9.4-42 | `tests/unit/sheet/test_render.py::test_regression_canvas_shows_a_front_ensemble_below_the_sheet`             | `sheet/render.py` (`render_sheet`, `SheetCanvas`)                    | tests sheet rendering, which leaves the library                      | Phase 5                  |
| UP-9.4-46 | `tests/unit/sheet/test_templates.py::test_regression_customize_resize_does_not_keep_landmarks_off_the_sheet` | landmarks kept by `customize` after a resize                         | tests landmarks, which leave the library                             | Phase 5                  |

#### Zones in the show layer (3)

| ID        | test node                                                                                                     | leaving name or module              | reason                                          | phase it was assigned to |
| --------- | ------------------------------------------------------------------------------------------------------------- | ----------------------------------- | ----------------------------------------------- | ------------------------ |
| UP-9.7-47 | `tests/unit/show/test_sections.py::test_regression_join_after_split_keeps_a_zone_window_across_the_split`     | zone windows in `join_sections`     | tests zone windows, which leave the library     | Phase 3                  |
| UP-9.7-73 | `tests/unit/show/test_validate.py::test_regression_validate_show_reports_zone_selectors_naming_unknown_spots` | zone selectors in `validate_show`   | tests zone validation, which leaves the library | Phase 3                  |
| UP-9.7-74 | `tests/unit/show/test_validate.py::test_regression_validate_show_reports_degenerate_zones`                    | degenerate zones in `validate_show` | tests zone validation, which leaves the library | Phase 3                  |

#### Dropped tasks (E2, F2) (9)

| ID        | test node                                                                                          | leaving name or module        | reason                                                                     | phase it was assigned to |
| --------- | -------------------------------------------------------------------------------------------------- | ----------------------------- | -------------------------------------------------------------------------- | ------------------------ |
| UP-9.4-18 | `tests/unit/sheet/test_coords.py::test_regression_to_coords_rejects_unknown_style`                 | `sheet/coords.py` `to_coords` | F2: tests `to_coords`, which leaves the library                            | Phase 2 (dropped)        |
| UP-9.4-27 | `tests/unit/sheet/test_bounds.py::test_regression_nearest_landmarks_rejects_fractional_k`          | `nearest_landmarks`           | F2: tests `nearest_landmarks`, which leaves the library                    | Phase 2 (dropped)        |
| UP-9.4-28 | `tests/unit/sheet/test_bounds.py::test_regression_nearest_landmarks_rejects_nan_point`             | `nearest_landmarks`           | F2: tests `nearest_landmarks`, which leaves the library                    | Phase 2 (dropped)        |
| UP-9.4-29 | `tests/unit/sheet/test_bounds.py::test_regression_nearest_landmarks_rejects_unknown_kind`          | `nearest_landmarks`           | F2: tests `nearest_landmarks`, which leaves the library                    | Phase 2 (dropped)        |
| UP-9.4-32 | `tests/unit/sheet/test_templates.py::test_regression_customize_rejects_non_numeric_size`           | `customize`                   | F2: tests `customize`, which the new sheet model replaces                  | Phase 2 (dropped)        |
| UP-9.4-37 | `tests/unit/sheet/test_templates.py::test_regression_sheet_templates_rejects_unknown_surface_type` | `sheet_templates`             | F2: tests `sheet_templates`, which the new sheet model replaces            | Phase 2 (dropped)        |
| UP-9.4-38 | `tests/unit/sheet/test_render.py::test_regression_pdf_embeds_no_wall_clock_dates`                  | `sheet/render.py` PDF         | F2: tests sheet PDF rendering, which leaves the library                    | Phase 2 (dropped)        |
| UP-9.5-55 | `tests/unit/export/test_video.py::test_regression_ffmpeg_start_failure_is_wrapped`                 | `e8s.export.video`            | E2: tests ffmpeg start failure in video export, which leaves the library   | Phase 2 (dropped)        |
| UP-9.5-56 | `tests/unit/export/test_video.py::test_regression_audio_mux_has_a_timeout`                         | `e8s.export.video`            | E2: tests the ffmpeg mux timeout in video export, which leaves the library | Phase 2 (dropped)        |

#### UP-9.4-45 (1)

| ID        | test node                                                                                 | leaving name or module       | reason                                             | phase it was assigned to      |
| --------- | ----------------------------------------------------------------------------------------- | ---------------------------- | -------------------------------------------------- | ----------------------------- |
| UP-9.4-45 | `tests/unit/sheet/test_models.py::test_regression_show_rejects_zone_id_shared_with_sheet` | zones (`Show.zones`, `Zone`) | tests zone ID validation, which leaves the library | Phase 2 (F1 does not flip it) |

#### Counts

| Group                   | IDs |
| ----------------------- | --- |
| Export                  | 33  |
| Sheet                   | 17  |
| Zones in the show layer | 3   |
| Dropped tasks (E2, F2)  | 9   |
| UP-9.4-45               | 1   |
| Total                   | 63  |

### Fixed by a kept Phase 2 task (context, not retired)

These IDs test code that is kept or survives the move, and flip when their lane merges (E1 for
export, F1 for sheet). Source: `git diff 14eef50 <lane branch> -- tests`.

| ID        | test node                                                                                           | task | branch             |
| --------- | --------------------------------------------------------------------------------------------------- | ---- | ------------------ |
| UP-9.4-08 | `tests/unit/sheet/test_models.py::test_regression_sheet_rejects_negative_size`                      | F1   | `feat/p2-f-sheets` |
| UP-9.4-09 | `tests/unit/sheet/test_models.py::test_regression_sheet_rejects_one_point_outline`                  | F1   | `feat/p2-f-sheets` |
| UP-9.4-10 | `tests/unit/sheet/test_models.py::test_regression_sheet_rejects_malformed_ref`                      | F1   | `feat/p2-f-sheets` |
| UP-9.4-11 | `tests/unit/sheet/test_models.py::test_regression_sheet_rejects_duplicate_landmark_ids`             | F1   | `feat/p2-f-sheets` |
| UP-9.4-14 | `tests/unit/sheet/test_models.py::test_regression_guide_line_rejects_no_points`                     | F1   | `feat/p2-f-sheets` |
| UP-9.4-44 | `tests/unit/sheet/test_models.py::test_regression_sheet_rejects_landmark_alias_colliding_with_name` | F1   | `feat/p2-f-sheets` |
| UP-9.5-12 | `tests/unit/export/test_publish.py::test_regression_claim_spot_rejects_a_naive_time`                | E1   | `feat/p2-e-export` |
| UP-9.5-14 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_a_naive_time`                  | E1   | `feat/p2-e-export` |
| UP-9.5-29 | `tests/unit/export/test_data.py::test_regression_csv_writes_large_floats_without_exponent`          | E1   | `feat/p2-e-export` |
| UP-9.5-30 | `tests/unit/export/test_data.py::test_regression_csv_keeps_cue_seconds_above_one_thousand_exact`    | E1   | `feat/p2-e-export` |
| UP-9.5-34 | `tests/unit/export/test_data.py::test_regression_export_json_include_accepts_a_single_field_name`   | E1   | `feat/p2-e-export` |
| UP-9.5-43 | `tests/unit/export/test_positions.py::test_regression_import_positions_normalizes_facing`           | E1   | `feat/p2-e-export` |
| UP-9.5-44 | `tests/unit/export/test_positions.py::test_regression_import_positions_rejects_ids_with_spaces`     | E1   | `feat/p2-e-export` |

### Kept (context, not retired)

These IDs sit in folders that lose code, but test behaviour that stays.

| ID        | test node                                                                                                     | surviving name                         | why                                                                  |
| --------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------------- | -------------------------------------------------------------------- |
| UP-9.5-41 | `tests/unit/export/test_positions.py::test_regression_import_positions_reads_a_utf8_bom`                      | `import_positions`                     | survives in `e8s/show/`; BOM handling stays                          |
| UP-9.5-42 | `tests/unit/export/test_positions.py::test_regression_import_positions_reads_semicolon_delimited_csv`         | `import_positions`                     | survives in `e8s/show/`; delimiter handling stays                    |
| UP-9.7-60 | `tests/unit/show/test_manage.py::test_regression_set_counts_rescale_shifts_facing_overrides_and_zone_windows` | `set_counts` rescale                   | facing-override half survives; split the test when zones are removed |
| UP-9.3-82 | `tests/unit/cast/test_rewrite.py::test_regression_stale_selector_does_not_block_unrelated_delete`             | selector rewrite in `cast/rewrite.py`  | selector-rewrite logic survives                                      |
| UP-9.3-83 | `tests/unit/cast/test_rewrite.py::test_regression_old_glued_selector_does_not_block_relabel`                  | selector rewrite in `cast/rewrite.py`  | selector-rewrite logic survives                                      |
| UP-9.7-79 | `tests/unit/show/test_validate.py::test_regression_validate_show_warns_about_placements_far_off_the_sheet`    | `validate_show` off-sheet warning      | an off-sheet warning is needed with any sheet model                  |
| UP-9.7-80 | `tests/unit/show/test_validate.py::test_regression_validate_show_reports_unpinned_sheet_without_a_store`      | `validate_show` sheet dependency check | stays until the new sheet model replaces it                          |

### Ledger line

| Moment                                                                     | Default suite line |
| -------------------------------------------------------------------------- | ------------------ |
| (a) `main` at `8b92d66`                                                    | `Ledger: 339 open` |
| (b) After tasks E1 and F1 merge (the 13 IDs above flip)                    | `Ledger: 326 open` |
| (c) After v0.6.0 deletes the 63 retired tests with their code (only these) | `Ledger: 263 open` |

Lines (b) and (c) count only the changes named; other Phase 2 tasks flip more IDs in between.
`uv run pytest -m defect --co -q` prints `Ledger: 340 open` at `8b92d66`: the 339 of the default
suite plus the one slow ID, UP-9.1-72, which `nox -s slow` reports as `Ledger: 1 open`.

A retired ID stays a strict xfail until its code is deleted at v0.6.0. It is then deleted with
that code, in the same change, never earlier.

## Addendum 2026-11-22: no removal before the replacement exists

The maintainer accepted a rule on 2026-11-22: no public name is removed before its replacement
exists in the library. The timeline above removes several names at v0.6.0 whose replacements it
marks "added by v0.6.0". Those replacements now arrive in v0.7.0, so each such name keeps its
`DeprecatedWarning` from v0.4.0 and is removed in v0.7.0, in the release that adds the
replacement. A name with no replacement ("Nothing: leaves the library") is unaffected, and so are
the interchange names at their old path. Earlier sections stay as written; where they say
"added by v0.6.0", read v0.7.0.

Why: a consumer that follows the warning needs something to move to. Removing a name one release
before its replacement exists leaves a release with neither. At the time of this addendum none of
`frames`, `locate`, `at_location`, `Location`, `markings_near`, `floor`, `sheets`, `sheet`,
`field`, `Marking`, `on_sheet`, `coordinate_table` or `describe_transition` is in the library.

Each row was checked against the replacement it names. The rows not listed here are unchanged.

| Names                                       | Count    | Warns from | Gone in (was)     | Why                                                                                         |
| ------------------------------------------- | -------- | ---------- | ----------------- | ------------------------------------------------------------------------------------------- |
| Interchange at its old path                 | 4        | `v0.4.0`   | `v0.6.0` (same)   | The replacement is the same name, defined in `e8s/show/`, which exists at v0.4.0            |
| Publishing                                  | 19       | `v0.4.0`   | `v0.6.0` (same)   | No replacement                                                                              |
| Print and PDF                               | 10       | `v0.4.0`   | `v0.7.0` (v0.6.0) | Replacement `coordinate_table` and `describe_transition` is not yet in the library          |
| Tables and the format registry              | 9        | `v0.4.0`   | `v0.7.0` (v0.6.0) | Replacement is arrays from `frames`                                                         |
| Video                                       | 3        | `v0.4.0`   | `v0.6.0` (same)   | No replacement                                                                              |
| pandas results                              | 5        | `v0.4.0`   | `v0.6.0` (same)   | The names stay and return arrays; no new name is needed                                     |
| Coordinate wording                          | 6        | `v0.4.0`   | `v0.7.0` (v0.6.0) | Replacement is `locate`, `at_location`, `Location`                                          |
| Landmarks and zones                         | 14       | `v0.4.0`   | `v0.7.0` (v0.6.0) | Replacement is sheet markings and `markings_near`                                           |
| `proscenium_stage`                          | 1        | `v0.4.0`   | `v0.7.0` (v0.6.0) | Replacement is `floor`                                                                      |
| `SheetCanvas`, `draw_sheet`, `render_sheet` | 3        | `v0.4.0`   | `v0.6.0` (same)   | No replacement: rendering leaves the library                                                |
| Other sheet names that change shape         | up to 16 | `v0.4.0`   | `v0.7.0` (v0.6.0) | Replacement is `sheets`, `sheet`, `field`, `floor`, `Marking`, `on_sheet`                   |
| `Show.coordinates`, `Show.zones`            | 2        | `v0.4.0`   | `v0.7.0` (v0.6.0) | `to_coords`, `set_coordinates`, `zones_at` and `add_zone` read and write them until they go |
| `Spot.claimable`                            | 1        | `v0.4.0`   | `v0.6.0` (same)   | Belongs to publishing, which has no replacement                                             |
| Notes                                       | 7        | `v0.4.0`   | `1.0.0` (same)    | The `notes.json` document exists from v0.4.0                                                |

Rows that follow from the table:

- `Show.coordinates` and `Show.zones` are stored fields. ADR 0023 drops them at its v3 step at
  v0.6.0. That step cannot drop them before v0.7.0 without breaking the names above that use
  them. ADR 0023 needs its own addendum to say which format step drops them; this addendum does
  not decide it. `Spot.claimable` stays in the v3 step.
- The extras of ADR 0010 follow the last function that needs them: `qr`, `video` and `render`
  still go at v0.6.0. `tables` stays until v0.7.0, because `cue_sheet`, `to_pdf`, `to_csv` and
  `to_text` still accept a pandas table. `all` stays until v0.7.0 with it.
- The retired ledger IDs of the appendix are deleted with their code: IDs that test publishing,
  video, rendering and the stored `Spot.claimable` go at v0.6.0; IDs that test print, tables,
  coordinates, landmarks, zones and sheet templates go at v0.7.0. Until then each stays a strict
  xfail. The ledger line "(c)" of the appendix is reached only after v0.7.0; the split of the 63
  IDs by release is recomputed from this table when v0.6.0 is cut.
- ADR 0018 is still superseded at v0.6.0, because the publishing code it governs still leaves
  then.

Effect on the "Numbers":

| Measure                                    | Before            | After                         |
| ------------------------------------------ | ----------------- | ----------------------------- |
| Names gone at v0.6.0                       | 77, plus up to 16 | 35                            |
| Names gone at v0.7.0                       | 0                 | 42, plus up to 16 sheet names |
| Optional extras removed at v0.6.0 / v0.7.0 | 5 / 0             | 3 / 2 (`tables`, `all`)       |

The 35 at v0.6.0 are 4 interchange aliases, 19 publishing, 3 video, 5 pandas, 3 render and 1
stored field. The 42 at v0.7.0 are 10 print, 9 tables, 6 coordinate wording, 14 landmarks and
zones, 1 `proscenium_stage` and 2 stored fields. The total stays 77, plus up to 16 sheet names.
Every name still warns from v0.4.0; the warning period for the v0.7.0 names is three releases
instead of two.

### Correction 2026-11-22: `Spot.claimable` goes at v0.7.0

Format v3 ships at v0.7.0 (ADR 0023, addendum of the same date), and v0.6.0 keeps writing v2.
`Spot.claimable` is a stored field, and the library has no way to drop it before the v3 step, so
its removal moves from v0.6.0 to v0.7.0. It warns from v0.4.0 as before. In the addendum above,
the counts therefore change: 34 names go at v0.6.0 (4 interchange aliases, 19 publishing, 3
video, 5 pandas and 3 render) and 43 at v0.7.0, plus up to 16 sheet names. The v3 step drops
`Show.coordinates`, `Show.zones` and `Spot.claimable` together, so the open item about ADR 0023
is closed.

## Addendum 2026-11-23: notes leave `Show` (task N1)

Task N1 removed `Show.notes` (decision 3). The notes now live in the notes document at
`/notes/notes.json`, and `rewrite_note_anchors` (leaving in 1.0.0 with the other notes names)
keeps it in step with set and spot edits when the host calls it.

**Retired ledger IDs.** Three ledger tests built a `Show` holding notes and tested what the show
or `validate_show` did with them. Their code, `Show.notes`, is deleted, so decision 7 deletes
the tests with it, in the same change:

| ID        | test node                                                                                                 | reason                                                                                                                                                     |
| --------- | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| UP-9.7-51 | `tests/unit/show/test_manage.py::test_regression_remove_set_leaves_no_note_on_the_removed_set`            | `remove_set` holds no notes any more; dropping the notes of a removed set is a separate host call (`rewrite_note_anchors`), not a property of `remove_set` |
| UP-9.7-52 | `tests/unit/show/test_manage.py::test_regression_remove_set_leaves_no_note_on_a_vanished_transition`      | the same for a note on a transition that `remove_set` removes                                                                                              |
| UP-9.7-69 | `tests/unit/show/test_validate.py::test_regression_validate_show_reports_notes_anchored_to_missing_items` | `validate_show` checks a show, which holds no notes; the host-kept notes document is checked against a show only by the notes functions                    |

UP-9.7-70 (two notes with one ID) is not retired: its claim holds in the notes document, which
refuses note IDs that repeat ignoring case, so the test was repointed there and flipped. The
default ledger line falls from `Ledger: 189 open` to `Ledger: 185 open`.

**Notes from v1 files are never lost.** v1 is read until 2.0.0 (ADR 0023 decision 5), but
`Note`, `NotesDocument`, `import_notes` and the other notes names leave in 1.0.0. The readers of
v1 notes therefore do not depend on them:

- The note models are defined in the private module `e8s/show/_notes_document.py`;
  `e8s.notes.models` only re-exports them under their public names. No library module
  outside `e8s/notes/` imports `e8s.notes` (a test checks it).
- The stored-tree migration writes `/notes/notes.json` with the private models, and
  `migrate_documents` returns it as plain JSON bytes.
- For interchange documents, the private reader `_notes_json` in `e8s/show/interchange.py`
  returns the notes document as plain JSON, migrating a v1 show's notes; `import_notes` wraps it.

At 1.0.0 the public names and `e8s/notes/` are removed; the private models and readers stay
until v1 reading ends at 2.0.0. The release that removes `import_notes` gives hosts the v1
interchange notes as plain JSON through a path that does not leave, built on `_notes_json`; this
addendum adds no public name for it.

## Addendum 2026-11-23: no users, so the leaving names go in v0.4.0

The maintainer decided on 2026-11-23 that the library has no users, so every name on the leaving
timeline above is deleted in v0.4.0, the release that was to start warning about them. The
two-release warning of ADR 0009 is waived for these names only. ADR 0009's rule stands for every
later release, once the library has users. Earlier sections and addenda stay as written; where
they say a name warns from v0.4.0 or leaves in v0.6.0, v0.7.0 or 1.0.0, read that it is gone in
v0.4.0, except for the sheet names listed below.

**What goes in v0.4.0.**

- The `e8s.export` package, all 41 names: publishing, claims, join links and QR codes; print
  and coordinate sheets and the PDF writer; text and CSV tables and the format registry; video.
  The interchange names keep their top-level paths in `e8s.show.interchange`; only their old
  `e8s.export` paths go. The `qr` and `video` extras go with them.
- The `e8s.notes` package: `Note`, `NotesDocument`, `add_note`, `edit_note`, `remove_note`,
  `notes_for`, `notes_near`, `accept_draft` and `rewrite_note_anchors`, plus `import_notes`, the
  `notes=` keywords of `export_json` and `rename_spots`, and `RewriteReport.notes` and
  `RewriteReport.orphaned_notes`. Decision 3 and the addendum of the same date otherwise stand:
  migrating a stored v1 show still writes its notes as plain JSON to `/notes/notes.json`, through
  the private models in `e8s/show/_notes_document.py`, and hosts read that file themselves.
  `Anchor` stays public in `e8s.show.models`.
- Landmarks and zones (14 names), coordinate wording (6), `proscenium_stage`, and sheet rendering
  (`render_sheet`, `draw_sheet`, `SheetCanvas`). The `render` extra goes with the last code that
  used Pillow.
- The stored fields `Spot.claimable`, `Show.coordinates`, `Show.zones`, and `Sheet.landmarks`,
  `Sheet.zones` and `Sheet.default_coordinates`. Format v2 is not released, so its schema changes
  in place, and the v3 step of ADR 0023 no longer drops them. Reading a v1 show drops them and
  lists each one whose stored value differs from its v1 default in `MigrationReport.dropped`
  (one `DroppedFields` entry per stored object, with the stored values unchanged), so no stored
  data is lost silently and a host that still needs a value can keep it.
- Every alias of ADR 0009's kind: `ValidationError`, `rename_entities`, the `tol` and
  `precision` keywords, `Form.geometry`, the old `e8s.choreo.models` paths, `e8s.geo.analysis`
  and the geo functions that forwarded a `Set` to `e8s.choreo`.

**What stays until its replacement arrives.** The sheet names that change shape
(`sheet_templates`, `get_sheet`, `customize`, `football_field`, `gym_floor`, `GuideLine`,
`on_surface`, `blank_sheet`, `add_guide`, `remove_guide`, `save_sheet`, `template_ref`,
`SheetStore` and `InMemorySheetStore`) are the only way to build or store a sheet, so they stay as
current API and no longer warn. v0.7.0 replaces them directly with `sheets`, `sheet`, `field`,
`floor`, `Marking` and `on_sheet`, without a warning period. The `tables` extra stays for the five
pandas results, and `all` now holds only it.

**No deprecation machinery while there are no users.** With nothing left to warn about,
`DeprecatedWarning`, `warn_leaving`, `leaving_call` and the `LEAVING` and `DEPRECATED` tables are
deleted, with their tests and the snapshot's `deprecated` and `leaving` sections. Decisions 2 and
4 of this ADR and decision 5 of ADR 0009 describe machinery the library no longer has; a release
that has users and needs a warning period brings it back first.

**Capabilities absent until v0.7.0.** The replacements this ADR names (`frames`,
`coordinate_table`, `describe_transition`, `locate`, `at_location`, `Location`, `Marking`,
`markings_near`, `floor`, `sheets` and the others) still arrive in v0.7.0. Until then the library
has no coordinate wording, landmarks, zones, stage template, frame tables or print layout. This
supersedes, for these names only, the addendum of 2026-11-22 that no name is removed before its
replacement exists. ADR 0018 is superseded now: the publishing code it governs is gone.

**Retired ledger IDs.** 58 of the 63 IDs of the appendix test code that is now deleted, and are
deleted with it (decision 7). The other five, UP-9.4-30, UP-9.4-32, UP-9.4-34, UP-9.4-36 and
UP-9.4-37, test the template functions that stay, so they stay open. UP-9.7-60 loses its zone
half, as its appendix row planned, and stays open for the facing-override half.

| ID        | test node                                                                                                     | reason                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| UP-9.4-18 | `tests/unit/sheet/test_coords.py::test_regression_to_coords_rejects_unknown_style`                            | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-19 | `tests/unit/sheet/test_coords.py::test_regression_short_label_with_digit_round_trips_or_is_rejected`          | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-20 | `tests/unit/sheet/test_coords.py::test_regression_colliding_direction_labels_round_trip_or_are_rejected`      | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-21 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_negative_long_number`                     | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-22 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_leading_dot_number`                       | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-23 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_exponent_number`                          | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-24 | `tests/unit/sheet/test_coords.py::test_regression_from_coords_reads_number_glued_to_unit`                     | tests coordinate wording, deleted with e8s/sheet/coords.py   |
| UP-9.4-25 | `tests/unit/sheet/test_bounds.py::test_regression_landmark_anchor_ignores_repeated_closing_vertex`            | tests landmark lookup, deleted with the landmarks            |
| UP-9.4-26 | `tests/unit/sheet/test_bounds.py::test_regression_landmark_anchor_is_the_area_centroid`                       | tests landmark lookup, deleted with the landmarks            |
| UP-9.4-27 | `tests/unit/sheet/test_bounds.py::test_regression_nearest_landmarks_rejects_fractional_k`                     | tests landmark lookup, deleted with the landmarks            |
| UP-9.4-28 | `tests/unit/sheet/test_bounds.py::test_regression_nearest_landmarks_rejects_nan_point`                        | tests landmark lookup, deleted with the landmarks            |
| UP-9.4-29 | `tests/unit/sheet/test_bounds.py::test_regression_nearest_landmarks_rejects_unknown_kind`                     | tests landmark lookup, deleted with the landmarks            |
| UP-9.4-35 | `tests/unit/sheet/test_templates.py::test_regression_customize_resize_does_not_keep_items_off_the_sheet`      | tests zones or landmarks kept by a resize, deleted with them |
| UP-9.4-38 | `tests/unit/sheet/test_render.py::test_regression_pdf_embeds_no_wall_clock_dates`                             | tests sheet rendering, deleted with e8s/sheet/render.py      |
| UP-9.4-39 | `tests/unit/sheet/test_render.py::test_regression_svg_is_well_formed_with_control_characters_in_names`        | tests sheet rendering, deleted with e8s/sheet/render.py      |
| UP-9.4-40 | `tests/unit/sheet/test_render.py::test_regression_svg_draws_zone_holes`                                       | tests sheet rendering, deleted with e8s/sheet/render.py      |
| UP-9.4-41 | `tests/unit/sheet/test_render.py::test_regression_png_draws_zone_holes`                                       | tests sheet rendering, deleted with e8s/sheet/render.py      |
| UP-9.4-42 | `tests/unit/sheet/test_render.py::test_regression_canvas_shows_a_front_ensemble_below_the_sheet`              | tests sheet rendering, deleted with e8s/sheet/render.py      |
| UP-9.4-45 | `tests/unit/sheet/test_models.py::test_regression_show_rejects_zone_id_shared_with_sheet`                     | tests zone IDs, deleted with the zones                       |
| UP-9.4-46 | `tests/unit/sheet/test_templates.py::test_regression_customize_resize_does_not_keep_landmarks_off_the_sheet`  | tests zones or landmarks kept by a resize, deleted with them |
| UP-9.5-10 | `tests/unit/export/test_publish.py::test_regression_pause_cannot_reopen_a_closed_publication`                 | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-11 | `tests/unit/export/test_publish.py::test_regression_republish_from_closed_does_not_go_live`                   | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-13 | `tests/unit/export/test_publish.py::test_regression_claim_spot_rejects_a_time_before_publication`             | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-15 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_a_time_before_publication`               | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-16 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_an_unknown_spot`                         | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-17 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_crew_on_a_performer_spot`                | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-18 | `tests/unit/export/test_publish.py::test_regression_reassign_rejects_an_inactive_spot`                        | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-19 | `tests/unit/export/test_publish.py::test_regression_republish_after_a_spot_rename_keeps_the_claim`            | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-20 | `tests/unit/export/test_publish.py::test_regression_notify_changes_reports_a_deleted_set`                     | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-21 | `tests/unit/export/test_publish.py::test_regression_notify_changes_reports_a_new_set`                         | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-22 | `tests/unit/export/test_publish.py::test_regression_notify_changes_reports_a_coordinate_system_change`        | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-23 | `tests/unit/export/test_publish.py::test_regression_performer_view_needs_a_live_publication`                  | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-24 | `tests/unit/export/test_publish.py::test_regression_performer_view_checks_the_show_matches_the_publication`   | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-25 | `tests/unit/export/test_publish.py::test_regression_performer_view_after_deletion_gives_a_performer_hint`     | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-26 | `tests/unit/export/test_publish.py::test_regression_publication_version_detects_concurrent_claims`            | tests publishing and claims, deleted with e8s.export         |
| UP-9.5-31 | `tests/unit/export/test_data.py::test_regression_coordinate_sheet_csv_names_the_entity_and_performer`         | tests table formatting, deleted with e8s.export              |
| UP-9.5-32 | `tests/unit/export/test_data.py::test_regression_to_text_drops_tabs_and_carriage_returns`                     | tests table formatting, deleted with e8s.export              |
| UP-9.5-33 | `tests/unit/export/test_data.py::test_regression_to_text_aligns_wide_cjk_characters`                          | tests table formatting, deleted with e8s.export              |
| UP-9.5-36 | `tests/unit/export/test_pdf.py::test_regression_wide_table_stays_on_the_page`                                 | tests the PDF writer, deleted with e8s.export                |
| UP-9.5-37 | `tests/unit/export/test_pdf.py::test_regression_long_title_is_clipped_to_the_page`                            | tests the PDF writer, deleted with e8s.export                |
| UP-9.5-38 | `tests/unit/export/test_pdf.py::test_regression_non_latin_names_are_not_replaced_by_question_marks`           | tests the PDF writer, deleted with e8s.export                |
| UP-9.5-39 | `tests/unit/export/test_print_sheets.py::test_regression_crossing_labels_tell_both_sides_apart`               | tests print sheets, deleted with e8s.export                  |
| UP-9.5-40 | `tests/unit/export/test_print_sheets.py::test_regression_out_and_back_crossing_is_reported_twice`             | tests print sheets, deleted with e8s.export                  |
| UP-9.5-45 | `tests/unit/export/test_video.py::test_regression_short_audio_does_not_truncate_the_video`                    | tests video export, deleted with e8s.export                  |
| UP-9.5-46 | `tests/unit/export/test_video.py::test_regression_negative_sync_offset_delays_the_audio`                      | tests video export, deleted with e8s.export                  |
| UP-9.5-47 | `tests/unit/export/test_video.py::test_regression_sync_offset_past_the_audio_raises`                          | tests video export, deleted with e8s.export                  |
| UP-9.5-48 | `tests/unit/export/test_video.py::test_regression_track_gain_is_applied`                                      | tests video export, deleted with e8s.export                  |
| UP-9.5-49 | `tests/unit/export/test_video.py::test_regression_frames_cover_the_half_open_range`                           | tests video export, deleted with e8s.export                  |
| UP-9.5-50 | `tests/unit/export/test_video.py::test_regression_adjacent_ranges_do_not_duplicate_the_boundary_frame`        | tests video export, deleted with e8s.export                  |
| UP-9.5-51 | `tests/unit/export/test_video.py::test_regression_mp4_is_faststart`                                           | tests video export, deleted with e8s.export                  |
| UP-9.5-52 | `tests/unit/export/test_video.py::test_regression_mp4_carries_bt709_colour_tags`                              | tests video export, deleted with e8s.export                  |
| UP-9.5-54 | `tests/unit/export/test_video.py::test_regression_frames_do_not_rebuild_the_cast_ids_per_spot`                | tests video export, deleted with e8s.export                  |
| UP-9.5-55 | `tests/unit/export/test_video.py::test_regression_ffmpeg_start_failure_is_wrapped`                            | tests video export, deleted with e8s.export                  |
| UP-9.5-56 | `tests/unit/export/test_video.py::test_regression_audio_mux_has_a_timeout`                                    | tests video export, deleted with e8s.export                  |
| UP-9.5-57 | `tests/unit/export/test_video.py::test_regression_audio_section_limits_playback`                              | tests video export, deleted with e8s.export                  |
| UP-9.7-47 | `tests/unit/show/test_sections.py::test_regression_join_after_split_keeps_a_zone_window_across_the_split`     | tests zone windows across a split, deleted with the zones    |
| UP-9.7-73 | `tests/unit/show/test_validate.py::test_regression_validate_show_reports_zone_selectors_naming_unknown_spots` | tests zone validation, deleted with the zones                |
| UP-9.7-74 | `tests/unit/show/test_validate.py::test_regression_validate_show_reports_degenerate_zones`                    | tests zone validation, deleted with the zones                |

| Measure (2026-11-23)                      | Value                                                                                                                  |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Public names removed                      | 41 export, 10 notes, 24 sheet, 2 alias, 1 claim, 3 other (`DeprecatedWarning`, `MAX_IMAGE_PIXELS`, `MAX_VIDEO_PIXELS`) |
| Public names added                        | 1 (`DroppedFields`)                                                                                                    |
| Optional extras removed                   | 3 of 5 (`qr`, `video`, `render`)                                                                                       |
| Default suite ledger line, before / after | `Ledger: 185 open` / `Ledger: 127 open`                                                                                |
| Ledger IDs retired by this addendum       | 58                                                                                                                     |

## Addendum 2026-11-23: the floor readers arrive in v0.5.0

The maintainer decided on 2026-11-23 that `frames`, `coordinate_table` and
`describe_transition`, the replacements the decision and the addendum of 2026-11-22 place by
v0.6.0 and then v0.7.0, arrive in v0.5.0. Earlier sections and addenda stay as written; where
they say these three are added by v0.6.0 or v0.7.0, read v0.5.0. `locate`, `at_location`,
`Location` and the other sheet names keep their own timeline.

They come in a narrower shape than the 1.0 specification describes, because the library now
holds only space and time:

- `frames(show, start, end, fps=30, who="all")` returns `Frames`: frame times every 1/fps
  seconds of show time, their counts (still during a hold), and x, y and facing arrays shaped
  (frames, spots). Each frame equals `PathEngine.sample` at its count, bit for bit.
- `coordinate_table(show, who="all", sets=None, *, unit="m")` returns `CoordinateTable`: each
  spot's PathEngine position at each set in the stage frame (x from audience-left to
  audience-right, y away from the audience, origin at the sheet's front-center), converted
  only through `convert` and never rounded. Rounding and wording for display belong to
  callers, as the coordinate wording deleted in v0.4.0 did.
- `describe_transition(show, transition, who="all")` returns `TransitionDescription`: each
  spot's segments with kind, start, counts, direction of travel, distance, stride in meters
  per step and pace, alike spots grouped. Step style, hold style and route scripts have no
  source in the model yet, so the description leaves them out; N-to-5 step wording belongs to
  a pack.

All three take an optional `engine=` so a caller reading many times compiles once.

| Measure (2026-11-23, Apple silicon, compiled engine) | Value                 |
| ---------------------------------------------------- | --------------------- |
| Public names added                                   | 8                     |
| `frames`, one 8-count transition at 30 fps, tier L   | 15 ms (budget 50 ms)  |
| `coordinate_table`, every spot and set, tier L       | 261 ms (budget 0.2 s) |

## Addendum 2026-12-05: UP-9.1-16 is unreachable since `MAX_COORD_M`

The maintainer retired one more ledger ID on 2026-12-05. Its test can no longer reach the
defect it records: the model caps every stored coordinate at `MAX_COORD_M` (1e6 m), so the test
fails on that cap, not on the accuracy loss it was written for.

**Retired ledger IDs.**

| ID        | test node                                                                                    | reason                          |
| --------- | -------------------------------------------------------------------------------------------- | ------------------------------- |
| UP-9.1-16 | `tests/unit/geo/test_shapes.py::test_regression_arc_through_is_accurate_far_from_the_origin` | unreachable since `MAX_COORD_M` |

- **Its claim.** `arc_through` lost 4.8 cm of a 1 km radius when the arc sat 10,000 km from the
  origin. That arc's centre (about 1e7 m) is now refused with SchemaError by the cap.
- **At the largest legal distance.** With the centre at 999,000 m, where the arc's points reach
  1e6 m, the error is 3.9e-7 m on v0.4.0 and on Phase 4's code, inside the test's 1e-6 m
  tolerance. The defect does not appear anywhere the cap allows.
- **Two tests replace it.**
  `test_arc_through_far_past_the_coordinate_cap_is_refused` checks that the original input
  raises SchemaError (code `SCHEMA`).
  `test_arc_through_is_accurate_at_the_largest_legal_distance` checks the same arc with its
  centre at 999,000 m: its radius stays within 1e-6 m.
- **`arc_through` is unchanged.**
- **Ledger line.** The default ledger line falls by one.
