# ADR 0015: Repository layout v2

- Status: Accepted (2026-11-24)
- Date: 2026-11-24
- Deciders: the maintainer (abj360)

## Context

A repository stores each show as a linear history of revisions. A revision names a tree (stored
path to blob digest), and blobs are content-addressed. Two adapters implement it:
`InMemoryRepository` (`e8s/show/repositories.py`) and `FileRepository`
(`e8s/show/file_repository.py`). The file layout has not changed since v0.1:

```
<root>/<show id>/objects/<sha256>        blobs, verified by hash on read
<root>/<show id>/trees/<revision>.json   the revision record and its whole tree
<root>/<show id>/next/root, next/<rev>   the history: each link file holds its child's ID
```

Creating `next/<parent>` with an exclusive hard link is the compare-and-swap that lands a commit;
Phase 1 proved one winner in every 8-process race. Everything else about the layout is the
audit's list of open problems (`docs/upgrade-plan.md`, section 9.7, item 10 and "Upgrades" 1, 3,
4, 6 and 7), and Phase 2 added more (its Appendix A rows 34, 52 to 62, 71 to 74, 93, 94 and 96 to
101):

- **History costs grow with history.** `head()` follows the `next/` chain and parses every tree
  record on the way, so it is O(revisions x tree size). `revisions_since`, `get_revision` and the
  conflict check call it again. `events_since` decodes two whole shows per revision.
- **A one-spot edit re-encodes the whole show.** `save_show` runs `encode_show` over all 181
  documents of a 300 x 60 show, then compares bytes; 84% of the save is that encode.
- **No version on the layout.** Nothing on disk says which layout a root uses, so a later layout
  cannot refuse an older reader or be refused by one.
- **Durability and hygiene.** No directory `fsync` after a link; a commit that loses the race
  leaves its tree record behind (UP-9.7-28); a crashed writer leaves `.tmp-*` files nothing removes
  (UP-9.7-27); there is no `fsck` and no garbage collection; deleting a `next/` file rolls the
  head back silently.
- **File systems.** On a case-insensitive file system (APFS and NTFS by default) `Show` and `show`
  share one folder (UP-9.7-14); a trailing dot is stripped by Windows (UP-9.7-16); a long ID leaks
  `NAME_TOO_LONG`; a file system without hard links (exFAT, many network shares) cannot commit at
  all (`NO_HARDLINKS`).
- **Merging is too coarse to be useful and too fine to be safe.** A whole transition is one
  overlap key, while counts and paths of the same transition are separate keys
  (UP-9.7-46). `diff_show` misses groups, the pack, set cues and labels, placement notes and
  selections (UP-9.7-38 to -43). Proposals are not stored at all, and `accept` never marks one
  accepted (UP-9.7-34).
- **Fonts.** A show that uses a user font reopens only when the caller passes a registry holding
  that font; otherwise it fails closed with `MissingFontError` (text stage 1 limit).

Three decisions bound this one. ADR 0007 decision 10 and ADR 0023 decision 4 version the folder
layout apart from the document format: v0.5.0 writes no new document format, and stored models
stay format v2. ADR 0003 keeps permissions with the host, so nothing here checks who writes.
ADR 0026 limits what storage may call on a model: attributes, `replace`, `to_json` and
`from_json`, plus `FrozenModel`'s private helpers where a validation context is needed. Notes left
the show in v0.4.0 (ADR 0021): the notes document is `/notes/notes.json`, a plain document of the
tree that storage carries and never interprets.

### Measured today

On an Apple M4 (10 cores, 16 GB, APFS, macOS 26.6.2), Python 3.14.8, `main` at `a6ef3ca`
(v0.4.0 plus release notes), load average 1.5 to 1.8, on 2026-11-23. The show is
`seeded_show(11, 300, 60)`: 181 stored documents, 14.35 MB, the largest 167 KB. Times are the
minimum of 5 rounds unless marked. Script:
`~/.cache/showpy-scratch/phase-3/measure_storage.py` and `measure_parts.py`.

| Operation                                                 | Memory   | Files   | Budget  |
| --------------------------------------------------------- | -------- | ------- | ------- |
| `head()`, 1,001 revisions (two-set show)                  | 0.001 ms | 62.8 ms | < 1 ms  |
| `head()`, 201 revisions, 300 x 60                         | 0.001 ms | 20.9 ms | < 1 ms  |
| `events_since`, 200 revisions, 300 x 60                   | 6.35 s   | 11.70 s | < 1 s   |
| One-spot edit saved, 300 x 60                             | 191 ms   | 195 ms  | < 50 ms |
| One-spot edit saved at 201 revisions, 300 x 60            | 201 ms   | 243 ms  | < 50 ms |
| First save of the whole show (cold caches)                | 364 ms   | 494 ms  | (none)  |
| `load_show` at 201 revisions, 300 x 60                    | 315 ms   | 257 ms  | (none)  |
| `validate_show`, 300 x 60                                 | 2.01 s   |         | < 1 s   |
| Load, edit and save, mean per revision while building 200 | 507 ms   | 605 ms  | (none)  |
| Load, edit and save, mean per revision, 1,000 (two-set)   | 1 ms     | 138 ms  | (none)  |

Where the one-spot save goes (memory backend, cProfile, 232 ms profiled): `show_changes` 194 ms,
of which `encode_show` 193 ms (120 model dumps, 184 `json.dumps` calls); the commit's validity
check 32 ms with a warm decode cache.

Where `events_since` goes (memory, 20 revisions, 120 ms per revision): decoding the two whole
shows of each revision 47 ms each, and comparing them model by model (`_edit_ops`, 378,180
`__eq__` calls) 71 ms. The parts a narrower path would use cost far less: `json.loads` of one
69 KB `set.json` 0.22 ms; `content_hash` of a revision body 0.008 ms; `validate_set` of one
300-spot set 0.19 ms; `Show.replace(sets=...)` after a one-set edit 2.4 ms. `validate_paths` of
one transition costs 27.3 ms (continuity runs the engine for all 300 spots), so re-checking the
two transitions around an edited set whole already takes 54.5 ms.

After 201 revisions of the 300 x 60 show the file repository holds 588 files, 18.2 MB.

File-system primitives under the repository root (APFS, 4 KB files, median of 200 unless marked):

| Primitive                                 | Median   | p95      |
| ----------------------------------------- | -------- | -------- |
| `os.link` (today's compare-and-swap)      | 0.293 ms | 0.971 ms |
| `O_CREAT \| O_EXCL` create and 4 KB write | 0.069 ms | 0.227 ms |
| `fsync` of a 4 KB file                    | 0.038 ms | 0.088 ms |
| `fsync` of the directory                  | 0.001 ms | 0.003 ms |
| `F_BARRIERFSYNC` of a 4 KB file (of 100)  | 0.396 ms |          |
| `F_FULLFSYNC` of a 4 KB file              | 3.505 ms | 4.458 ms |
| `lstat` of one path (minimum of 1,000)    | 0.003 ms |          |
| Read 1,000 files of 200 bytes (minimum)   | 11.1 ms  |          |

The root is case-insensitive: after `mkdir Show`, `show` exists.

Earlier measurements at the caps (task X2 of Phase 2, 2026-11-23, an arm64 machine under load
average 5 to 10, so absolute times are inflated): a one-spot save takes 0.10 s at 300 x 60 and
5.5 s at 300 x 1,000 sets (16.7 times the sets, 55 times the time), 0.58 s at 5,000 x 2 and 3.9 s
at 5,000 x 60; `events_since` over 2 revisions takes 4.0 s at 300 x 1,000.

## Decision

The repository gets a second layout, written by every release from v0.5.0, and the history,
encoding, merging and proposal code is rebuilt on it. Each numbered decision below names the
problem it closes.

1. **A layout version file.** A layout-2 root holds `layout.json`:
   `{"format": "e8.repository", "layout": 2}`. It is created with an exclusive create when the
   first show is stored, and it is the last thing an upgrade writes (decision 15), so a root
   either has a complete layout or none. A root with `<id>/next/root` folders and no
   `layout.json` is layout 1. A higher `layout` raises `VersionError` (code `VERSION`) naming
   the layout and the newest this release reads. Any other content raises `StorageError` (code
   `CORRUPT`). The layout number changes only when the folder grammar changes. A new kind of
   document never changes it (decision 11).

2. **O(1) `head()`: numbered slots written once, as the compare-and-swap and the log.** Layout 2
   stores a show as:

   ```
   <root>/layout.json
   <root>/tmp/                               every writer's temp files (one file system)
   <root>/assets/<sha256>                    the file-backed asset store (decision 14)
   <root>/shows/<folder>/show.json           manifest: {"id": "<show id>"}, plus legacy_before
   <root>/shows/<folder>/log/<seq>           one revision per slot: 000000000001, 000000000002, ...
   <root>/shows/<folder>/records/<rev>.json  revision record, its sequence number and its tree
   <root>/shows/<folder>/objects/<sha256>    blobs
   ```

   - **Commit.** Write the blobs and the record, then claim slot `parent seq + 1` with an
     exclusive create. The slot holds the revision (`id`, `parent`, `at`, `changed`) as one line
     of canonical JSON. The writer that creates the slot lands; every other writer gets
     `ConflictError` listing what landed. This is the same one-winner rule as today's
     `next/<parent>` link, keyed by position instead of by parent.
   - **Head.** A process remembers the last sequence number it saw per show. `head()` checks
     that slot `s + 1` is absent (one `lstat`) and returns slot `s`. On a miss it gallops forward
     (`s + 1`, `s + 2`, `s + 4`, ...) and bisects back. A cold process starts at 0, so at most
     `2 log2(n) + 2` lookups: 22 at 1,000 revisions. There is no `HEAD` file to keep
     consistent: Windows refuses to replace a file a reader holds open, and a stale hint would be
     a second source of truth.
   - **Log.** `revisions(show_id)` reads the slots in order; they are small and never change.
     `revisions since r` reads `r`'s sequence number from its record and reads only the later
     slots, so the conflict check and `events_since` cost O(revisions since), not O(history).
   - **Checks on every read.** Each slot's `parent` must equal the previous slot's `id`, and its
     `id` must name a record whose `seq` is the slot's number; a gap, a fork or a mismatch raises
     `StorageError` (code `CORRUPT`) naming the slot. A commit that claims slot `n` also checks
     that slot `n + 1` is absent, so a deleted slot cannot be refilled silently.
   - **The memory backend** keeps a list per show under its lock, as today, and creates a show's
     log only when its first commit lands (today a failed first commit leaves an empty show
     listed).

3. **Verified reads.** Blobs are re-hashed on every read, as today. Records are verified too: the
   revision ID is recomputed from the record (parent, time and the digests of the changed paths,
   all held in the record) and must equal the record's name and its slot. Revisions written by
   v0.1 and v0.2 carry IDs of the old hashing scheme (ADR 0014 decision 5); an upgraded show
   stores `legacy_before`, the first sequence number written under the current scheme, and only
   slots before it may carry an old-scheme ID. Every read failure is `StorageError` with a code:
   `CORRUPT`, `IO`, `NAME_TOO_LONG` or `TOO_LARGE`.

4. **Durability: directory `fsync` and one full flush per commit.** Every created file is
   flushed before it is linked or named, and its directory is flushed after (0.001 ms on APFS).
   On macOS, where `fsync` does not order writes on the drive, blobs and the record get
   `F_BARRIERFSYNC` and the slot gets `F_FULLFSYNC` (3.5 ms), so a commit that has returned
   survives power loss and nothing a slot names can be lost before the slot. Windows has no
   directory flush; NTFS journals its metadata, and the file flushes stay. Decision needed D3.

5. **`fsck` and `gc`.**
   - `fsck(root, show_id=None) -> FsckReport` reads and changes nothing. It checks the layout
     file, every manifest, every slot (chain, gaps, torn slots), every record (ID, sequence,
     tree paths, digests), every reachable blob (present, re-hashed), and lists unreachable
     records and blobs, temp files and anything else under the root as findings with codes.
   - `gc(root, *, at, confirm) -> GcReport` removes unreachable records and blobs and stale temp
     files. Without `confirm=True` it reports what it would remove and removes nothing. It never
     touches a slot, a manifest or a reachable object.
   - `fsck(root, repair=True, confirm=True)` removes one thing only: a torn last slot, which a
     crashed writer without hard links can leave (decision 7). Nothing references it.

6. **Temp files.** Writers create temp files only under `<root>/tmp/`. A commit removes its own
   temp files on every path, and removes temp files whose modification time is more than
   `STALE_TEMP_AGE = timedelta(hours=24)` before the commit's `at` (UP-9.7-27). A commit that
   loses the race removes its record unless the winning slot names the same revision
   (UP-9.7-28); its blobs stay until `gc`, because another commit may share them. The library
   reads no clock: the cut-off comes from the caller's `at`. Decision needed D4.

7. **A hard-link-free fallback.** The first commit through a `FileRepository` probes a hard link
   inside `tmp/`. Where links work, every file is written to `tmp/` and linked into place, as
   today. Where they fail with `EPERM`, `EXDEV` or `ENOTSUP`, files are created in place with
   `O_CREAT | O_EXCL`, written in one call and flushed. A slot is at most 4 KB, so a reader that
   finds it empty or cut short retries the read three times and then raises `StorageError`
   (code `CORRUPT`) whose hint names `fsck(root, repair=True, confirm=True)`. Blobs are verified
   by hash, so a torn blob is found on read. `NO_HARDLINKS` is no longer raised by a commit.

8. **Encoded show folders on every file system.** A show's folder is
   `<slug>-<first 16 hex of sha256(b"e8s.show-folder\n" + show id)>`. The slug is the ID
   lower-cased, with every character outside `[a-z0-9_]` replaced by `_`, cut to 32 characters.
   So `Show` and `show` get different folders on a case-insensitive file system (UP-9.7-14), a
   trailing dot never reaches the file system (UP-9.7-16), no folder is a Windows device name,
   and no folder name passes 49 characters. The manifest holds the real ID; `shows()` reads the
   manifests. New show IDs follow ADR 0006 (`check_id`, so no `-`); IDs already stored in a
   layout-1 repository keep their spelling through the upgrade. The string
   `e8s.show-folder` is a frozen wire name.

9. **Per-document encoding and caches.**
   - Encoding is memoized by the identity of each document's source objects (a `Set`, the forms
     of one set, a `TransitionSpec`, the cast), held strongly in a bounded cache so an identity
     is never reused while cached. A one-spot edit builds one new `Set` and shares every other
     object, so `save_show` encodes the documents of that set only.
   - The commit check decodes only the documents whose digests changed (the decode cache keyed by
     path and digest exists today) and checks the model rules those documents touch, instead of
     assembling and validating the whole show.
   - Validation gets the same treatment: `revalidate(previous, before, after) -> ValidationReport`
     re-runs only the checks whose items changed (decision 11), and path continuity only for the
     changed spots' rows, because one whole transition costs 27.3 ms. Its result must equal
     `validate_show(after)`; a property test over random edits holds it to that.
   - Caches are bounded by bytes, not entries, and live on the repository, so every workspace on
     it shares them. A workspace keeps the tree and the migrated view of the revision it reads.
   - The cold first commit of a process decodes per document too; it has no budget of its own.

10. **`events_since` by digest.** A revision's `changed` paths and two trees give the digests that
    changed; only those documents are decoded (from the cache when warm), and events are derived
    from the item changes in them (decision 11). Whole shows are never decoded per revision.

11. **Item-level change tracking, three-way merge, and documents split by design role.**
    - **Items.** Every stored value has an item key: a placement role of one spot in one set
      (`placement/<set key>/<spot>/<role>`), a form, a path row of one spot in one transition, a
      set's counts, its labels, its order, a spot, a group, a selection, a pin, and one item each
      for the sheet, the timeline and the show's metadata. A table in the library maps each
      model field to its item; a test fails when a stored field has no row.
    - `changes(before, after) -> ChangeSet` compares the `to_json()` of items, skipping objects
      the two shows share by identity, so it costs what changed. `diff_show` becomes a rendering
      of a `ChangeSet` and is complete by construction (UP-9.7-38 to -43).
    - `merge(base, ours, theirs) -> MergeResult` applies every item changed on one side only,
      keeps items changed the same way on both, and reports every item changed differently on
      both as a `MergeConflict`. A merged show that the models refuse (a placement of a spot the
      other side deleted) is reported as a conflict on the items involved, never repaired.
      `blame(ws, item) -> Revision | None` and `id_changes(before, after) -> IdChanges` read the
      same item keys.
    - **Design roles.** A placement splits into roles: `drill` (`x`, `y`, `on_field`, `form`,
      `order`), `facing` (`facing`), `labels` (`note`) and `pin` (`pinned`); a set into `timing`
      (`counts`), `labels` (`label`, `cue`) and `build` (`source_hash`, `state`). Three agents
      that move, turn and annotate the same spots of one set merge with no conflict.
    - **Documents follow roles.** Layout 2 stores a set as `/sets/<key>/set.json` (ID, key,
      timing, build, form list), `drill.json`, `facing.json` and `labels.json`, and the cast as
      `/cast/cast.json`, out of `show.json`. The data inside is format v2 unchanged (ADR 0023
      decision 4): the split decides which file holds a field, not its shape, and
      `export_json` does not change. The decoder reads both document sets: a tree whose
      `set.json` holds `placements` is a layout-1 tree (older revisions and upgraded shows), and
      the first save re-encodes it as roles, in one revision that changes no content, as ADR 0014
      decision 5 does for non-canonical bytes. A tree that holds both forms of one set is refused.
    - **Room for documents that do not exist yet.** The layout fixes the grammar
      `/sets/<key>/<name>.json`, `/transitions/<a>-<b>/<name>.json`, `/cast/<name>.json` and the
      reserved roots `/props/` and `/tracks/`. Which names a tree may hold is set by the format
      version in `show.json`: a later format adds a document (a state track, prop spots) without
      a new layout, and a reader refuses a name its format does not define, so it fails closed.

12. **Persisted proposals.** A proposal is a document of the show's tree,
    `/proposals/<id>.json`, so it is versioned, verified and conflict-checked like every other
    document, and needs nothing new from a backend. Its states are `open`, `accepted` (with the
    revision that applied it), `rejected` (with a reason) and `withdrawn`; `stale` is derived (an
    open proposal whose items changed since its base), never stored. `accept` merges the proposal
    into the head (`merge(base, head, base + change)`) and writes the result and the `accepted`
    state in one revision, so a proposal is never applied without being marked. Accepting twice
    names the accepted state (UP-9.7-34); a proposal made before the first save is accepted
    against the root (UP-9.7-35); overlap is per item, so a rescale and a newer row of the same
    transition conflict (UP-9.7-46) and a deleted form is never resurrected (UP-9.7-91).
    `preview_proposal` shows the merge result on the head. `changes`, `diff_show` and
    `events_since` ignore `/proposals/`.

13. **The public backend protocol and its conformance kit.** The seam between the repository
    and its storage is one small protocol, `RepositoryBackend`, with two adapters in the library
    (memory, files) and room for more (SQLite, an object store):

    ```python
    class RepositoryBackend(Protocol):
        def shows(self) -> list[str]: ...
        def head(self, show_id: str) -> str: ...
        def log(self, show_id: str, *, since: str = ROOT_REVISION) -> list[Revision]: ...
        def tree(self, show_id: str, revision_id: str) -> Mapping[str, str]: ...
        def blob(self, show_id: str, digest: str) -> bytes: ...
        def commit(
            self, show_id: str, revision: Revision, tree: Mapping[str, str], blobs: Mapping[str, bytes]
        ) -> None: ...
    ```

    Its interface is more than the signatures, and the kit checks all of it: exactly one winner
    per parent across threads and processes; a returned commit is visible to every later read; a
    failed commit changes nothing visible; `head()` is O(1) amortized; reads are verified; every
    failure is `StorageError` with a code or `ConflictError`; IDs and paths are never trusted from
    storage. `DocumentRepository(backend)` keeps every rule that is not storage (known paths,
    decodable documents, ID checks, caches), so an adapter cannot weaken them.
    `e8s.show.conformance.check_backend(make_backend) -> ConformanceReport` ships in the wheel
    and needs no test framework. The stateful, crash-injection and fuzz suites live in `tests/`.
    `DocumentRepository` drops the twelve single-document helpers (`get_set`, `put_set`,
    `list_sets`, `get_script`, `put_script`, `get_paths`, `put_paths`, `get_forms`, `put_forms`,
    `get_timeline`, `get_limits`, `get_waivers`): with role documents a set is four files, and
    `get_show`, `put_show`, `transaction` and the `Workspace` cover each use. Decision needed D7.

14. **A file-backed asset store, and fonts in the tree.** `FileAssetStore(root)` stores bytes
    under `<root>/assets/<sha256>` with the same exclusive-create, flush and verified-read rules
    as blobs, and returns `asset:sha256:<hex>` URIs like `InMemoryAssetStore`. It is the
    `AssetStore` for media a host keeps beside a show (audio). Font bytes go in the show's own
    tree instead, as `/assets/fonts/<sha256>.json`, written by `save_show` for every text form
    whose font is not bundled: they then land in the same revision as the form that needs them,
    are verified and garbage-collected with it, travel in an archive, and need no second store.
    `load_fonts(ws) -> FontRegistry` returns the bundled fonts plus the fonts of the tree, so a
    reopened show rebuilds its text forms with no caller registry. Decision needed D8.

15. **Layout 1 is read until 2.0.0, and upgraded by copy.**
    - `FileRepository(root)` on a layout-1 root opens it read-only: shows, revisions, trees,
      blobs and `load_show` work as in v0.4.0 (v1 and v2 documents both migrate in memory, as
      today), and every write raises `VersionError` (code `OLD_LAYOUT`) whose hint names
      `upgrade_repository`. Layout 1 is read for as long as format v1 is (ADR 0007 decision 8),
      by a frozen copy of today's reader.
    - `upgrade_repository(source, target) -> UpgradeReport` reads a layout-1 root and writes a
      layout-2 root at `target`, never touching `source`. Each revision keeps its ID, parent,
      time and tree (ADR 0014: revision IDs are names and are never rewritten); blobs are
      hard-linked where the two roots share a file system and copied otherwise; every blob and
      record is verified on the way; `layout.json` is written last. A crash leaves a target with
      no `layout.json`, which is refused and can be deleted and redone. The host swaps the
      folders, so rolling back is keeping `source`.
    - Committed fixtures: the v0.1.1, v0.2.0 and v0.3.0 repositories stay, and a v0.4.0
      repository written by the `v0.4.0` tag is added. Each one loads read-only, upgrades, loads
      with the same shows at every revision, and takes a write.

16. **A portable archive with history.** `export_archive(repo, show_id) -> bytes` writes one show's
    slots, records and reachable blobs as a ZIP with stored entries, sorted names and zeroed
    times, so equal histories give equal bytes. `import_archive(repo, data) -> str` verifies
    every entry as `fsck` would and refuses a show ID that exists. Decision needed D9.

### Decisions needed

Accepted by the maintainer on 2026-11-24: D1 to D10 as recommended below.

Each line: the question, the recommendation, and the cost if the recommendation is wrong.

- **D1. Role documents are layout, not format.** Recommendation: yes; the split of a set into
  `set.json`, `drill.json`, `facing.json` and `labels.json` and of the cast into `cast.json`
  ships in layout 2 at v0.5.0 with format v2 unchanged, reading ADR 0023 decision 4 as "no model
  or interchange shape changes". Cost if wrong: the split waits for format v3, and the
  three-agent merge works on decoded items only, with the per-set document still re-encoded
  whole (69 KB per one-spot save at 300 spots).
- **D2. Slots instead of a `HEAD` file.** Recommendation: numbered slots with a galloping
  search, no head file. Cost if wrong: a cold `head()` does up to 22 `lstat` calls at 1,000
  revisions instead of 1 read; a head file can be added later as a cache without a layout bump.
- **D3. Full flush on macOS.** Recommendation: `F_BARRIERFSYNC` for blobs and records,
  `F_FULLFSYNC` for the slot, always on (about 3.5 ms per commit, inside the 50 ms save budget).
  Cost if wrong: either 3.5 ms per commit spent for safety a host did not need, or, without it, a
  commit reported durable that power loss rolls back.
- **D4. Stale temp age from the caller's time.** Recommendation: 24 hours before the commit's
  `at`. Cost if wrong: a host whose `at` runs more than 24 hours ahead of the file system's clock
  deletes a concurrent writer's temp file; that writer fails with `StorageError` (code `IO`) and
  retries, and no data is lost because nothing it wrote had landed.
- **D5. Show IDs.** Recommendation: new shows follow ADR 0006 (`check_id`, no `-`, 64
  characters); stored layout-1 IDs keep their spelling. Cost if wrong: hosts that name shows with
  hyphens must rename them; the library's own examples change `show-1` to `show_1`.
- **D6. Spot renames between revisions.** Recommendation: `id_changes` reports set renames
  exactly (set keys never change) and spot renames only when one spot disappears and one appears
  with equal placements in every set; anything else is a removal and an addition. A stable spot
  key is a format change and waits for format v3. Cost if wrong: a host that follows spots
  across a rename-and-move sees a removal and an addition until v3.
- **D7. The single-document repository helpers go.** Recommendation: delete the twelve helpers;
  there are no users. Cost if wrong: thin wrappers come back, additive, in a later release.
- **D8. Fonts in the tree, media in the asset store.** Recommendation: as decision 14. Cost if
  wrong: fonts move to the asset store later, which needs a pass over every stored text form.
- **D9. The archive is a ZIP.** Recommendation: ZIP with stored entries (`zipfile`, opens on
  every desktop); not tar, not CBOR. Cost if wrong: a second archive reader later; the 1.0 show
  file is a separate format either way.
- **D10. Release.** Recommendation: layout 2 ships as v0.5.0, the storage release ADR 0023's
  table names. Cost if wrong: none to the code; only the tag moves.

## Alternatives

- **Keep layout 1 and cache the head in memory.** Rejected: every new process still pays O(history)
  once per show (62.8 ms at 1,000 revisions of a two-set show), two processes disagree until
  each rewalks, and none of the hygiene, file-system or durability problems goes away.
- **A `HEAD` file replaced by compare-and-swap.** Rejected: there is no portable atomic
  compare-and-swap on a file's contents. A lock file (`O_EXCL`) plus `os.replace` is two steps a
  crash can split, and Windows refuses to replace a file a reader holds open.
- **One append-only log file (`log.jsonl`, `O_APPEND`).** Rejected: appends are atomic only up to
  the pipe buffer on some systems and not at all on network shares, two appenders on one parent
  both "win", and the compare-and-swap would still need a second mechanism.
- **SQLite as the file backend.** Rejected for the default: one file is opaque to agents that read
  the repository with plain tools, locking on network shares is unreliable, and a single
  corrupted page loses every show. The backend protocol and the kit (decision 13) keep it open as
  an adapter.
- **Text-level three-way merge of JSON documents.** Rejected: canonical JSON with two-space indent
  puts one field per line, but two edits of one placement's `x` and `facing` touch adjacent lines
  and conflict, and a merge of bytes can produce JSON the models refuse. Items are the unit
  designers and agents think in.
- **Split documents by agent or owner.** Rejected: ownership is the host's (ADR 0003). Roles are
  what a person or agent changes in a set, whoever they are.
- **Proposals in a side store with their own history.** Rejected: a second compare-and-swap, a
  second history and a second conformance surface, for data that fits in the tree.
- **Rewrite layout-1 repositories in place.** Rejected: a crash halfway leaves a root that neither
  release reads, and rolling back needs a copy anyway.
- **Hash-only show folders.** Rejected: folders become unreadable to a person or agent browsing
  the root; the slug costs nothing and the hash keeps them distinct.

## Consequences

- **Breaking, with no deprecation period** (there are no users): layout 2 is the only layout
  written; the twelve single-document helpers are deleted (D7); new show IDs follow ADR 0006
  (D5); `RepositoryBackend` gains `head` and `log(since=)`; `revisions_since` is deleted
  (`log(since=)` replaces it).
- A host upgrades each repository once with `upgrade_repository`, keeps the source until it is
  satisfied, and then deletes it. A v0.4.0 reader does not see a layout-2 root's shows: it finds
  no `<id>/next/root` folders. Release notes for v0.5.0 say to copy first, as ADR 0023 asks.
- An upgraded show's first save writes one extra revision that re-encodes its documents as roles
  and changes no content.
- `events_since`, `diff_show`, proposal overlap, `blame` and `id_changes` share one item table;
  a stored field added later must get a row, and a test enforces it.
- A refused migration still makes every read of that v1 revision raise: it fails closed, as in
  v0.4.0.
- The library still offers no protection against a caller that holds a backend (ADR 0003): a
  raw `backend.commit` skips `DocumentRepository`'s checks. `fsck` finds what that breaks.
- **Limitations, stated plainly.** Deleting files under a root by hand can still lose history:
  `fsck` detects a missing slot, record or blob but cannot restore it. Timelines, sheets and the
  show's metadata merge as one item each until later formats split them. Whole-show
  `validate_show` keeps its cost (2.01 s at 300 x 60); this ADR makes only the incremental path
  fast.

## Numbers

Targets are the phase plan's exit criteria, measured with the same script on the same machine.

| Measure                                                  | Today                | After              |
| -------------------------------------------------------- | -------------------- | ------------------ |
| `head()`, files, 1,000 revisions                         | 62.8 ms              | < 1 ms             |
| `head()`, files, cold process, 1,000 revisions (lookups) | 1,000 record parses  | at most 22 `lstat` |
| `events_since`, 200 revisions, 300 x 60, memory / files  | 6.35 s / 11.70 s     | < 1 s each         |
| One-spot save, 300 x 60, memory / files                  | 191 ms / 195 ms      | < 50 ms each       |
| One-spot save at 300 x 1,000 and at 5,000 x 60           | 5.5 s / 3.9 s (X2)   | < 100 ms each      |
| `events_since`, 2 revisions, 300 x 1,000                 | 4.0 s (X2)           | < 100 ms           |
| Incremental validation of a one-spot edit, 300 x 60      | none (2.01 s whole)  | < 50 ms            |
| Documents encoded by a one-spot save, 300 x 60           | 181                  | the edited set's   |
| Layout version markers on disk                           | 0                    | 1 (`layout.json`)  |
| File systems a commit works on                           | with hard links only | any                |
| Ledger IDs this layout closes directly (decisions 6, 8)  | 4 open               | 0 open             |
| Show-layer ledger IDs the phase closes                   | 42 open              | 1 left (Phase 5)   |
| Released writers with a committed fixture                | 3                    | 4 (adds v0.4.0)    |

## What would change our mind

- A backend that cannot offer a create-if-absent primitive (some object stores): then the
  protocol takes an explicit `compare_and_set(show_id, seq, revision)` and the file adapter
  implements it with today's slots.
- Merge conflicts between roles turn out common in practice (two roles edited from one gesture):
  then the role table moves fields, which needs no layout change.
- Measured `head()` on a network share passes 1 ms because `lstat` round-trips are slow: then a
  head hint file is added as a cache, still checked by one slot probe.
- A host needs v0.4.0 and v0.5.0 to write one repository at once: then layout 2 keeps a layout-1
  `next/` chain in step, for one release.

## References

- Audit `docs/upgrade-plan.md`: section 2 standard 6; section 9.7 items 8 to 11, "History and
  collaboration defects", "Measured performance", "Upgrades" 1, 3, 4, 6 and 7, "Missing
  capabilities"; section 10 "Phase 3".
- Phase 2 plan `docs/superpowers/plans/2026-11-18-phase-2-foundations.md`: Appendix A rows 34,
  52 to 62, 71 to 74, 79, 82, 93, 94, 96 to 99 and 101; Appendix B, Phase 3 rows.
- Ledger tests: UP-9.7-14, UP-9.7-16, UP-9.7-27, UP-9.7-28 (this layout); UP-9.7-32 to -35,
  UP-9.7-38 to -43, UP-9.7-46, UP-9.7-91 (items, merge and proposals).
- Code: `e8s/show/repositories.py`, `e8s/show/file_repository.py`, `e8s/show/storage.py`,
  `e8s/show/integrity.py`, `e8s/show/documents.py`, `e8s/show/document_reading.py`,
  `e8s/show/decode_cache.py`, `e8s/show/history.py`, `e8s/show/collab.py`,
  `e8s/show/changes.py`, `e8s/show/models.py` (`Revision`, `Proposal`), `e8s/geo/fonts.py`.
- Related: ADR 0003 (permissions belong to the host), ADR 0004 (stable set keys), ADR 0006 (ID
  pattern; show IDs move here), ADR 0007 (format v2; layout versioned apart), ADR 0014
  (canonical hashing; revision IDs are never rewritten), ADR 0016 (fonts as content-hashed
  assets), ADR 0021 (scope; notes leave the show), ADR 0023 (format versions), ADR 0026 (the
  public model interface).
- Plan: `docs/superpowers/plans/2026-11-24-phase-3-storage.md`.

## Addenda

### Addendum 2026-11-24: the v2 tree schema accepts both layouts

The maintainer decided on 2026-11-24 that `e8s/schemas/e8.show.v2.json`, which describes a stored
tree as a map from document path to document, is widened with no version bump. Until layout 1
retires at 2.0.0, it accepts the layout-1 documents (`set.json` holding `placements`, `cast` in
`show.json`) and the role documents (`set.json` with `placement_order`, `drill.json`,
`facing.json`, `labels.json` and `/cast/cast.json`), so older trees still validate. A tree that
holds both forms of one set still fails to decode. Model and interchange shapes are unchanged:
the schema's model definitions stay as they are, and `export_json` writes the same bytes.

### Addendum 2026-11-27: `events_since` decodes the show documents each revision changed

Decision 10 ships in part. `events_since` finds what each revision changed by comparing the blob
digests of its tree and its parent's tree, never from the revision record's `changed` list. A
revision that changed a show document gets its show from `Workspace.show_at`. The decode cache
decodes only the documents that revision changed, but the show is still assembled and validated
whole. Events come from `changes()` between that show and the one before it. A revision that
changed no show document, such as a comment-only revision, decodes nothing. Its comment events
come from the two comment documents.

Measured on 2026-11-27 on an Apple M4, Python 3.14.8, load average 3.2 to 3.8. The show is
`seeded_show(11, 300, 60)` with 200 one-spot revisions, each moving one spot in one set. Times
are the minimum of 3 rounds, with the base revision's show already decoded. That first decode
adds 0.20 s.

| Operation                                       | Before (4f4cda58) | After  | Budget |
| ----------------------------------------------- | ----------------- | ------ | ------ |
| `events_since`, 200 revisions, memory           | 4.99 s            | 1.32 s | < 1 s  |
| `events_since`, 200 revisions, files            |                   | 1.54 s | < 1 s  |
| Documents decoded (decode cache misses), memory | 200               | 200    |        |

Where the 1.32 s goes: `show_at` assembling and validating each whole show takes 0.80 s, and
`changes()` between two whole shows takes 0.50 s. The budget is not met. Meeting it means
deriving events from the item values of the changed documents alone, without assembling either
show. That needs a document-level item reader, which belongs with the item table. It is
follow-up work, to start once the item reader of the Phase 3 diff and merge work (lane C) is on
`main`.

### Addendum 2026-11-27: `events_since` reads only the documents each revision changed

Decision 10 now ships for the revisions an editing session makes. A revision that changed set,
role, forms, paths, sheet or timeline documents, and kept every set's ID, is read part by part
through the workspace's decode cache. Each changed document is decoded and checked as a
whole-show decode checks it. The items the revision changed are listed from those documents
alone (`tree_changes`, which a property test holds equal to `changes()` of the two whole shows),
and the events come from those items. The payloads read only the sets, paths and forms the events
name. The one wider read is the stored paths into a set whose counts changed, since they take the
new counts. No show is assembled or validated for such a revision.

A revision that changed show.json, the cast document or a set's ID is still compared as two
whole shows, and so is a tree of an older format or of layout 1. Those changes reach items stored
in other documents: the set order, the pins, the transitions and forms that name a set. A
revision whose parent holds no show is decoded whole once, as before. A parity property test
compares `events_since` with a frozen copy of the whole-show derivation over random edits of
every kind, renumbers, pins, removed sets and cast edits included.

Limitation: a revision read part by part does not rerun the `Show` model's cross-document rules.
None can break from the documents such a revision changes. Form keys follow form IDs, set IDs and
keys are unchanged, and the set count and extensions live in show.json. The tree-wide path checks
of a whole-show decode do run on every such revision. A future `Show` rule that reads a set,
forms, paths, sheet or timeline document together with another document must also be checked by
the part reader, or such revisions must be read whole.

Measured on 2026-11-27 on an Apple M4, Python 3.14.8, with other lanes running (load average 4 to
8). The probe is the one of the previous addendum: `seeded_show(11, 300, 60)`, 200 one-spot
revisions moving one spot in one set to two alternating positions, minimum of 3 rounds, base
revision's show already decoded. The last two rows give every revision new bytes, so each one
misses the decode cache once.

| Operation                                        | Before (686d2abc) | After  | Budget |
| ------------------------------------------------ | ----------------- | ------ | ------ |
| `events_since`, 200 revisions, memory            | 1.81 s            | 0.11 s | < 1 s  |
| `events_since`, 200 revisions, files             | 1.29 s            | 0.35 s | < 1 s  |
| `events_since`, 200 revisions, new bytes, memory | 1.18 s            | 0.40 s | < 1 s  |
| `events_since`, 200 revisions, new bytes, files  | 2.43 s            | 0.62 s | < 1 s  |
| Shows assembled and validated, 200 revisions     | 200               | 0      |        |

The new-bytes Before figures were measured in review, on the same probe. The table gives the
fastest round. Repeated calls in one process cost more. Over six new-bytes calls in memory with a
collection forced before each, the calls after the first took 0.36 to 0.38 s. Without forced
collections, three of six calls took 0.68 to 0.69 s: the garbage collector's full pass over the
cached decodes ran inside them. The review measured about 0.75 s with collections and up to about
1.0 s on repeated calls without them. The margin to the 1 s budget is thin there. Profiled, about
two thirds of that case is decoding the changed set: a set decodes from set.json and its three role
documents together, so the unchanged facing and labels documents are parsed again. About a fifth
is comparing the set's 300 placements. Caching each role document's parsed rows by digest would
remove the first part.

### Addendum 2026-11-27: what lane A built differs from decisions 3, 5, 7 and 15

Decisions 3, 5, 7 and 15 are kept. Building them changed these details; the code is the source
of truth, and this addendum records where it departs from the text above.

- **Decision 5, repair.** `fsck(root, repair=True, confirm=True, at=...)` needs the caller's
  time `at`, keyword-only and with a time zone; a repair without it, or `confirm` without
  `repair`, raises `StorageError` (code `NOT_CONFIRMED`). A torn file is removed only once it was
  last modified more than `STALE_TEMP_AGE` (24 hours) before `at`, so a writer that is only
  paused keeps its file. Besides a torn last slot, a repair removes a torn `show.json` of a show
  with no slot and a torn `layout.json` of a root with no show folder: the only states those
  files reach are a first write that stopped part way.
- **Decision 7, torn slots and links.** A slot that stays empty or cut short after three rereads
  (pauses of 1, 10 and 100 ms) raises `StorageError` with code `TORN_SLOT`, not `CORRUPT`, and
  the hint names the repair call. A slot holds the revision's `changed` paths, so it can pass
  4 KB; a torn slot is one that is not one finished line of canonical JSON, found by parsing,
  never by size. A commit never raises `NO_HARDLINKS`: a link refused with `EPERM`, `EXDEV` or
  `ENOTSUP`, by the first probe or by a later link, switches that writer to exclusive creates.
- **Decision 5, gc.** `gc` moves an unreachable record or blob aside in its own folder as
  `.gc-<name>` and removes it only if it is still the file it moved and no slot landed
  meanwhile; otherwise the file goes back. A gc that stops part way leaves `.gc-` files, which
  `fsck` reports and the next confirmed `gc` puts back, freshened. A stored file counts as the
  same file across time only when its device, inode, size, modification time and change time
  are all unchanged (`durable_reads.file_identity`); an inode of 0 never proves it. Whether two
  files hold the same content is decided by their bytes alone, never by metadata.
- **Decision 3, `legacy_before`.** An upgrade writes `legacy_before` as one past the last copied
  slot whose revision ID does not recompute under the current scheme, so every later copied
  record is checked like a native one; a history with no such slot gets no `legacy_before` at
  all. The v0.4.0 fixture gets 3 (only its second revision is old-scheme), v0.3.0 gets 3, v0.1.1
  and v0.2.0 get 4.
- **Decision 3, the legacy prefix in the manifest.** `show.json` of an upgraded show holds three
  keys together, or none: `legacy_before`, `legacy_count` (`legacy_before - 1`) and
  `legacy_digest`, the SHA-256 of the canonical JSON list of the legacy slots' revision IDs in
  order. A native show's manifest holds only `id`. A manifest with some of the keys, or keys
  that disagree with each other, is `CORRUPT` on every read. `head` and `commit` check only
  that, and that `legacy_before` is at most the slot after the last, so a cold `head` stays at
  `2 log2(n) + 2` lookups. `log` (whenever it reads a legacy slot) and `tree` of a legacy
  revision check the digest once per backend; `fsck` checks it over the slots its walk reads and
  reports `BAD_RECORD` on `show.json`. A `legacy_before` moved within the legacy range or onto
  the slot after the last, or a legacy record swapped for another revision, is refused. Layout 2
  is unreleased, so the keys need no migration.
- **Decision 15, the upgrade.** `upgrade_repository` refuses a target that names the source in
  another case, Unicode normalization, through a symlink or `..`, by comparing files, not
  spellings. It refuses a symlink or special file anywhere it lists the source. It lists the
  source again and reads every head again just before it places `layout.json`, and raises
  `StorageError` (code `CONFLICT`) when a writer changed anything. It carries `<root>/assets/`.
  It links only blobs and assets the current user owns, since a later commit that reuses a blob
  sets its modification time; it copies the others. It lists the revision fields it drops (the
  v0.1 and v0.2 authorship keys) in `ShowUpgrade.dropped`. On a layout-1 root, `FileRepository`
  writes, `FileAssetStore.put`, `fsck` and `gc` all raise `VersionError` (code `OLD_LAYOUT`)
  whose hint is the runnable upgrade call.
- **Correction 2026-11-27, decision 15.** Comparing files covers only the folders of the target
  that exist. A target that spells `..` or `.` below a folder that does not exist yet, or runs
  through a symlink to nothing, is refused by its spelling (`StorageError`, code `BAD_PATH`)
  before anything is written, even where it would land outside the source: creating the missing
  folders would let the file system follow `..` into the source.
- **Correction 2026-11-27, decision 15.** Only `..` is refused below a missing folder. A `.`
  never reaches the check: `x/./y` names `x/y`, and the upgrade creates and writes `x/y`.

### Addendum 2026-11-27: what the archive built differs from decisions 6 and 16 and D9

Decisions 6 and 16 and D9 are kept. Building the archive changed these details; the code is the
source of truth.

- **D9, the ZIP reader and writer.** The archive is a ZIP, but `e8s.show.archive_zip` writes and
  reads it by hand instead of through `zipfile`. `zipfile` reads the whole central directory into
  objects before any cap applies, walks it by size rather than by the entry count, and accepts
  overlapping entries, bytes before the first entry, comments and ZIP64. The reader accepts the
  one canonical form the writer emits: stored entries in ascending name order, the ZIP epoch as
  every time, no flag, no extra field, no comment, entries that tile with no gap or overlap. It
  checks the end record and the entry count before it walks the central directory, each entry's
  size cap before it reads the entry, and every CRC. The bytes equal what `zipfile` writes given
  the same fixed fields, and `zipfile` opens every archive.
- **Decision 16, limits.** An archive holds at most 65,534 entries and 2,147,483,647 bytes, so
  no field needs ZIP64. A revision adds a slot and a record, so at most 32,766 revisions fit and
  about 20,000 to 30,000 in practice, as blobs add entries: below `MAX_REVISIONS` (100,000).
  Export refuses a longer history before it reads it. An archive holds only a history whose
  every revision ID recomputes, under a show ID a new show may take; a show with a hyphenated ID
  or older-scheme IDs is refused at export with a message saying to save its head as a new show.
  None of the four released fixtures (v0.1.1, v0.2.0, v0.3.0, v0.4.0) exports after its upgrade.
- **Decision 16, import.** `import_archive` checks every entry before it writes anything, then
  commits each revision through the backend. It is resumable and idempotent, not atomic: a
  backend has no commit of several revisions. An import that stops leaves the revisions that
  landed, a complete shorter history; importing the same archive again finishes it, and an
  import into a show that holds the whole history writes nothing. Any other show under the ID is
  refused with `ConflictError`. The checks prove an archive consistent, not authentic: a
  self-consistent forged history imports, and no digest covers the show ID in the manifest.
- **Decision 6, the stale-temp cut-off.** A commit removes temp files modified more than
  `STALE_TEMP_AGE` before the earlier of its own time and the file system's now, clamped to the
  earliest time a datetime holds. The library reads no clock: the file system's now is the
  modification time of an empty temp file the commit writes, only when some temp file is old
  enough by the caller's time. A time far ahead of the file system's clock, as an imported
  archive may carry, no longer removes other writers' fresh temp files, and a time within a day
  of year one no longer overflows.

### Addendum 2026-11-28: torn-file rereads wait up to 3.6 s

Decision 7 is kept. The rereads the 2026-11-27 addendum lists (three, pausing 1, 10 and 100 ms)
were likely too short: on a loaded `windows-2022` runner a concurrent commit of a blob failed
with `CORRUPT` ("blob bytes do not match their digest") instead of a `ConflictError` naming the
winner (`test_one_winner_without_hard_links`, trial 98 of 200). The code allows one cause: the
writer without hard links that created the blob was held back for more than 0.111 s before
writing it, which reproduces the failure on macOS with a 0.3 s stall. The same gap failed a
commit meeting another writer's empty layout file, manifest or record with `CORRUPT`, and its
empty slot with `TORN_SLOT`.

- A file a writer may still be filling is now reread six times while it looks torn, pausing
  1 ms, 10 ms, 100 ms, 0.5 s, 1 s and 2 s, 3.611 s in all: the layout file, manifests, blobs and
  records a commit checks, and the last slot wherever it is read (commits, `head`, `tree`, `log`
  and `fsck`).
- `log` and `fsck` read a slot before the last once: a later slot lands only after its writer
  read that one whole, so no writer can still be filling it. They report a damaged earlier slot
  without a pause, so `fsck` over many damaged slots pays the pauses at most once per show for
  slots. `tree` and the legacy-prefix check still reread any slot they read; each stops at the
  first damaged one.
- A file still torn after the last pause is reported as before, so a stopped writer's file fails
  closed with the same code and hint until `fsck` or `gc` removes it. Such a read now takes
  3.6 s instead of 0.1 s before it fails.
- A writer held back for longer than 3.6 s still fails a concurrent commit closed. Without hard
  links no reader can tell a paused writer from a stopped one; a lock or a liveness signal would
  close the gap, and neither is part of this layout.

### Addendum 2026-11-28: without hard links, files are renamed into place

Decision 7 is kept as the last resort; decision 6 changes for writers without hard links. By the
maintainer's ruling, a commit that cannot hard-link now publishes each file whole with a rename
that never replaces a name, and creates files in place only where no such rename exists.

- **One ladder, probed once.** A `FilePlacer` probes the root's `tmp/` on its first placement:
  a hard link, else an exclusive rename, else the in-place create. A refusal on a later file
  moves it down one rung (a link refused across mounts goes to renames, a rename refused goes to
  creates). Link mode is unchanged.
- **The rename path.** The writer creates a temp file in the folder of the file it publishes,
  writes it, flushes it, closes it, renames it exclusively to the final name, and then flushes
  the folder with the flushes a commit already makes: `objects/` and `records/` before the slot,
  the slot's folder fully as the commit point, and the root, `shows/` and the show folder for
  `layout.json` and `show.json`. The same folder keeps the rename on one file system, and one
  folder flush makes both the new name and the temp file's removal durable.
- **Platform primitives**, reached through `ctypes` on first use, never at import, with no new
  dependency: Linux `renameat2(AT_FDCWD, ..., RENAME_NOREPLACE)`; macOS
  `renamex_np(..., RENAME_EXCL)`; Windows `os.rename`, which never replaces a file. On Windows a
  rename refused with error 5, 32 or 33 (an antivirus or indexer holding the file, or a name
  still being deleted) is tried again after 10, 50, 100 and 250 ms, then fails closed with
  `StorageError` (code `IO`). `ENOSYS`, `EINVAL`, `ENOTSUP`, `EOPNOTSUPP`, a missing libc symbol
  or another platform means no exclusive rename, which sends the placer to the in-place create.
- **A taken name** is reported as taken, as a refused link is: the temp file is removed and
  `place_or_check` compares the file already there, so an identical blob, record, manifest or
  layout file is accepted and the loser of a slot gets `ConflictError`.
- **What is impossible, per mode.** In link mode and in rename mode, no file under its final
  name is ever empty or cut short: a reader never waits for such a writer, and a writer that
  stops leaves only a temp file beside the name, which blocks nothing, so the retry lands at once,
  with no `CORRUPT` and no wait for `gc`. In those two modes the case recorded as a known
  limitation on 2026-11-27 (an empty blob or record blocking every retry for a day) and the torn
  layout file, manifest and slot no longer occur. In create mode all of them still occur, as
  before. `tests/property/test_storage_crash.py` checks every stop of every scenario for both
  crash kinds in all three modes.
- **Temp files outside `tmp/`.** A temp file a renaming writer left sits in the root, a show
  folder, `log/`, `records/` or `objects/`. `read_layout` reads a root holding only `tmp/`,
  `assets/` and temp files as an empty layout-2 root; `fsck` reports each such file as
  `STALE_TEMP` (an entry with a temp name that is no regular file as `UNKNOWN_FILE`); `gc`
  removes it once it is `STALE_TEMP_AGE` old. A commit's own sweep of stale temp files still
  covers only `tmp/`.
- **What stays for the in-place create:** the rereads of up to 3.611 s, `TORN_SLOT` and
  `CORRUPT` for a file still torn after them, the `fsck` repair of a torn layout file, manifest
  or last slot, and `gc` of a torn blob or record a day later. The rereads also stay for every
  file an older release, or a stopped in-place writer, left behind.
- **Limits (2026-11-28).** Which mode a volume gets is decided by the probe, not by its name:
  - macOS exFAT, and any volume where `renamex_np` refuses `RENAME_EXCL` with `ENOTSUP`, probes
    to create mode, so the empty blob or record that blocks a retry until `gc`, and the torn
    layout file, manifest and slot, still occur there. macOS FAT32 (msdos) accepts
    `RENAME_EXCL` and gets rename mode.
  - A Linux C library without a `renameat2` symbol (glibc before 2.28, some other libcs), and a
    Linux file system without `RENAME_NOREPLACE` (some network and FUSE mounts), fall to create
    mode too.
  - An unexpected errno from the rename probe, such as `EPERM` from a seccomp profile that
    forbids `renameat2`, fails the commit closed with `StorageError` (code `IO`) instead of
    falling through to create mode; only `ENOSYS`, `EINVAL`, `ENOTSUP` and `EOPNOTSUPP` fall
    through.
  - The Windows path is covered by fakes only, not on a Windows file system.
  - Three moves keep their earlier no-link fallbacks: `gc`'s set-aside and put-back of a record
    or blob (`move_new`: a link, else a rename after a lookup finds the name free), the
    upgrade's blob copy (the same `move_new`), and the asset store's own in-place create.
    Moving `move_new` onto the exclusive rename would make `durable_io` import the module that
    imports it, and changes `gc`'s put-back semantics, so it is left for a later task.
- **Numbers.** A first commit makes 37 write calls with renames, against 29 with links and 32
  created in place (the crash test's count, which includes the probes); a later commit makes 34,
  26 and 27. The crash test runs 24 exhaustive cases (4 scenarios, 3 modes, 2 crash kinds) in
  about 6 s on 6 workers.

### Addendum 2026-11-28: one revision is read by ID without the log

Decision 13's protocol listing gains a seventh method, `revision(show_id, revision_id) ->
Revision`. Before it, `DocumentRepository.get_revision` scanned `log()`, so a no-op write at the
head, `preview_proposal` and `accept` on an old base, and `revert` read every slot and record:
about 2,000 files and 71 ms at 1,000 revisions on macOS (320 ms in the Phase 3 scenario, whose
records are larger).

- **Files.** The record names its seq (decision 2), so no index is added and the format does
  not change. `revision()` reads the record, the slot it names and the slot before, and checks
  them as `log()` checks that slot: the slot holds the record's revision, its parent is the
  revision of the slot before, the record's ID recomputes outside the legacy prefix, the
  legacy digest holds inside it, the last slot is reread while torn, and the history cap
  applies. That is 3 file reads on a warm backend and 5 on a cold one, at any history length.
- **Misses read the log.** An unknown, malformed or other show's ID, and a record whose slot
  holds another revision (a lost commit's record), fall back to `log()`, so the error is the log
  lookup's: `UnknownRefError` with close matches, or the `CORRUPT` the log read raises.
- **Memory** looks up its per-show index; **layout 1** walks its chain, as its `head()` does.
- **Required, not defaulted.** A protocol gives a structural implementer no default method, and
  a `getattr` fallback that scans the log would hide exactly the O(n) read this removes. A
  backend with no faster lookup returns `revision_in_log(show_id, self.log(show_id),
revision_id)`. The kit's `revision_matches_log` check fails a backend whose `revision()`
  differs from `log()` or is missing.
- **Damage elsewhere.** `get_revision` no longer fails when another revision's slot or record is
  damaged; `log()`, `revisions()` and `fsck` still report it, and `tree()` and `read()` already
  behaved so.
- **Still O(n).** `events_since` and `changelog` read the whole log once (twice before): they
  need the revisions after `since`, and `Repository.revisions()` takes no `since`.

### Addendum 2026-11-29: a one-spot save encodes only what changed, at any show size

Decision 9's encode cache changes shape. The X2 benchmarks found a one-spot save of 3.6 to
4.9 s at 300 spots x 1,000 sets and at 5,000 x 60: those shows store 222 to 235 MB, more than
the 64 MiB byte bound, so the least recently used groups left before the save reached them and
the save re-encoded nearly the whole show.

- **Digests, not bytes.** The cache keeps, per group of sources, the blob digest of each
  document it encodes to. A save compares those digests with the base tree's and encodes only
  groups whose sources the cache lacks or whose stored digest differs. The cache keeps no
  encoded bytes.
- **Weak references.** Sources are referenced weakly, so the cache keeps no show alive, and an
  entry leaves once one of its sources is freed. This replaces "held strongly". Identity is
  still safe: an entry is used only while its referents are the very objects asked about.
  show.json's field values (strings, tuples) cannot be referenced weakly; their entries hold
  them, and at most 4 such entries are kept.
- **Bounded by groups, not bytes.** Each `DocumentRepository` owns one cache, and the cap is
  per cache, not per process. Entries, and the contents seeding checked, are capped at
  4 x (4 + 3 x `MAX_SETS`) = 12,016 groups each, least recently used first out. One show at
  the caps has at most 3,004 groups, so it always fits. The caps count entries, not bytes.
  Measured with `tracemalloc` at 300 x 1,000, an entry and its checked content average 1.4 KiB
  together, 4.2 MB for the show's 3,002 groups. That is an average, not a bound: a forms group
  adds about 130 bytes per form beyond the first, and forms per set have no cap. At about
  1.5 KiB per entry and per content, both caps full come to about 35 MiB per repository; sets
  with many forms raise that. The 4 held show.json entries keep up to 4 versions of the
  show-level fields alive. The old cache held 64 MiB of encoded bytes (67.6 MB traced at
  300 x 1,000), plus the source objects of every cached group.
- **The planned interface changed.** The Phase 3 plan names `EncodeCache(max_bytes:
int = ENCODE_CACHE_BYTES)` holding encoded bytes. The cache is now
  `EncodeCache(max_groups: int = ENCODE_CACHE_GROUPS)` with `changed(show, stored_digests,
only=None)` and `seed(...)`; `ENCODE_CACHE_BYTES` and `documents()` are gone, and
  `encode_show` takes no `cache`. None of these names is public.
- **Seeding reads the revision the show came from.** `load_show_at(ws, revision)` seeded the
  cache from the workspace head's tree, so after the head's contents were checked, an older
  show's objects were recorded with the head's digests, and putting an older set back into the
  head show and saving dropped the restore. This predates the digest cache. The seed now reads
  the tree of the revision the show was decoded at. A set's seed content also
  holds the digest of its forms document, which decoding relists the set's forms from.
- **The canonical check before a save** asks the same cache. It encodes a base document only
  when the cache lacks its sources.
- **The commit check still validates the whole show.** Decision 9's second point does not ship
  here. Instead, two per-object rules that every revalidation re-ran are now computed once per
  frozen object: a set's repeated-spot check and a transition's key check. A property test
  compares both with the rule computed from scratch. The stale-form check asks the base
  revision before it reads a form's spots, and `require_storable` looks up a form's set in the
  show's cached lookup instead of listing set IDs once per form.

Measured on 2026-11-29 on an Apple M4, Python 3.14.8, with the X2 `session` rows (min of 3
rounds, median in brackets, load 2.2 to 4.7, nothing else running):

| One-spot save       | Before (714cb958) | After          | Budget   |
| ------------------- | ----------------- | -------------- | -------- |
| 300 x 1,000, memory | 3,641 ms          | 58.6 (61.9) ms | < 100 ms |
| 300 x 1,000, files  | 3,958 ms          | 89.4 (91.4) ms | < 100 ms |
| 5,000 x 60, memory  | 4,855 ms          | 53.5 (54.6) ms | < 100 ms |
| 5,000 x 60, files   | 3,705 ms          | 63.0 (65.5) ms | < 100 ms |

The files row at 300 x 1,000 has about 10 ms of margin: a run beside another lane's test suite
(load 5) measured 167 ms.

Work is counted per save, at 8 x 40 and 8 x 160, by `test_save_work`. A save encodes 4
documents, the edited set's: 8 before, and 246 and 966 with the old byte cap cut to 256 KiB. It
lists set IDs 6 times (357 and 1,437 before), walks the rows of at most 2 transitions (39
and 159 before) and reads the spots of at most the edited set's forms (117 and 477 before).

What remains O(sets) per save is cheap but not free. At 300 x 1,000, building 3,002 document
groups and looking them up takes about 20 ms, and the whole-show validation takes 21 ms. The
files backend adds about 30 ms of tree, record and `F_FULLFSYNC` writes, which this addendum
does not change. The first save after a repository is reopened is separate work: it decodes the
whole base show through a cold decode cache.

### Addendum 2026-11-29: the first save after reopening a repository decodes only what it changed

Decision 9 left the cold first commit of a process without a budget. Measured by the storage
budgets (`tests/bench/test_storage_budgets.py`, `reopened` rows: a new `FileRepository` on the
same root, a new workspace, `load_show`, a one-spot edit, `save_show`), it took 228 ms at
300 x 60 and 7.5 to 10.3 s at the caps, against 20 ms for the same save within one session. The
commit check decoded the whole new tree: the new repository's decode cache was cold, while
`load_show` had just decoded the same documents through the workspace's own cache.

- **Decision.** A workspace records, for each show it decodes, the decode-cache entries the
  decode read, hit or miss: path, key (the path's digest and the digests of the documents read
  with it) and decoded document. `load_show` and `load_show_at` seed the repository's decode
  cache with the entries of the revision they return. Both caches decode in the current
  format's ID context under the same keys, so a seeded entry is exactly what a miss would
  decode. The commit check still assembles and validates the whole show, checks every changed
  path, and decodes every document the save changed.
- **Work.** At 20 and 80 sets (6 spots), the first save after reopening decodes 2 documents
  (the changed set's entry and the show.json format check) instead of 63 and 243, and reads 4
  distinct blobs (show.json, and the edited set's set.json and unchanged role documents).
  `tests/unit/show/test_reopened_save.py` counts both.
- **Refusals unchanged.** A seeded and a cold commit check refuse the same invalid writes with
  the same error, code, message, hint and context: garbled JSON, a schema-invalid or wrong-kind
  document, forms naming another set, a spot outside the cast, a cast dropping a placed spot, a
  set listed without its folder, a tree naming a blob neither sent nor stored, and bytes sent
  under a digest they do not hash to.
- **Behaviour change.** The commit check of the save after `load_show` no longer reads the
  documents that save leaves unchanged. `load_show` read each of them, checked it against its
  digest and decoded it; damage stored after the load is reported by `fsck` and by the next
  load, as it already was within one session. A commit through a repository that loaded
  nothing (a raw `transaction` or `put_show` on a new repository object) still reads and
  decodes the whole tree and refuses a damaged document.
- **Memory: seeds live with their show.** Seeding into a cache bounded only by 4,096 entries
  kept every loaded show's documents after the caller dropped the show: 62 MiB per dropped
  300 x 60 show and 1,029 MiB for one 5,000 x 60 show (tracemalloc), up to about 1.3 GiB per
  repository object in a load-only process. Seeded documents are therefore held by weak
  references (a tuple of forms or paths by each element), whatever their size, and are never
  evicted by the cache's bounds: they stay while the loaded show, a show derived from it with
  `replace()`, or a workspace keeps their objects alive (62 MiB at 300 x 60 is the show's own
  memory, not extra), and leave once those are freed. A dropped show leaves 0.3 MiB traced in
  the process and nothing in the cache, at 300 x 60 and at 5,000 x 60. A seeded document that
  cannot be weakly referenced (show.json's parsed object, an empty tuple) is held for as long
  as any weakly held document of the same seed lives. A newer load's objects replace an older
  seed of the same key. Weak reference callbacks only queue keys; entries are dropped under the
  cache's lock at its next call, and lookups return strong references, so a garbage collection
  during a save cannot free a document the save is reading. Every model a seeded document holds
  (`Show`, `Set`, `Form`, `TransitionSpec`, `Sheet`, `Timeline`, `Cast`) takes weak references
  on CPython 3.13 and 3.14, the versions `requires-python` allows.
- **A byte budget for the cache's own entries.** The documents the cache decodes itself, mostly
  the changed documents a commit check decodes, are bounded by `DECODE_CACHE_BYTES = 64 MiB`
  beside the 4,096 entries, least recently used first; an entry heavier than the whole budget
  is not kept. Each entry's weight estimates its decoded bytes: the stored bytes its decode
  parsed (the source records them, so nothing is read twice) times a factor measured per kind
  with tracemalloc (sets 5.15 to 5.49, forms 3.89 to 6.83, paths 4.08 to 4.46 at 6 x 20,
  300 x 60 and 5,000 x 60; factors used 5.5, 7.0, 4.5, and 7.0 for show-level documents),
  which runs 8 to 10% high for a whole show (66 MiB for 61 MiB at 300 x 60, 1,103 MiB for
  1,004 MiB at 5,000 x 60). The changed set of a 5,000-spot show is estimated at about 6.5 MiB,
  so a one-spot save's own decodes fit.
- **A budget for seeds too: rejected.** Bounding the seeded documents by the same budget
  (128 MiB, measured 2026-11-29) made every show past it decode its whole tree on each save,
  reopened or within one session: 5.4 to 6.5 s at the caps, files, against 53 to 89 ms with
  the whole show cached, because the commit check reads in load order and each miss evicted
  the next document it needed. Meeting the exits that way needs about 1.2 GiB per repository object.
- **Numbers** (final head, with the digest-based encode cache; min of rounds, Apple M4, 1-minute
  load 3.1 to 5.3; cap shows rebuilt untimed for the head's library digest). Reopened save, files:
  16.5 ms at 300 x 60 (243.9 ms before, 228 ms in the X2 run), 94.1 ms at 300 x 1,000, 78.1 ms at
  5,000 x 60. Session save: 91.9 ms files and 67.9 ms memory at 300 x 1,000, 67.2 ms files and
  52.3 ms memory at 5,000 x 60 (108.3 ms in a first run at load 4.2 to 5.3). A show derived with
  `replace()` after the loaded show is dropped, saved through the same workspace: 23.5 ms, 88.1 ms
  and 71.6 ms; its commit check decodes 2 documents at every size. Saved through a new workspace,
  the commit check still decodes 2, but the new workspace checks the stored documents are canonical
  and decodes them itself (444 ms at 300 x 60). `load_show` at 300 x 60 is unchanged (392 ms).
- **A pin per loaded show: rejected.** Releasing the seed when a finalizer on the loaded `Show`
  fires fails the usual editing pattern: the caller keeps only shows derived with `replace()`,
  which share the decoded sets, forms and paths, and drops the loaded one, so its next save
  would decode cold. Weak references to the documents themselves follow every holder.
- **Release notes.** A document blob damaged or deleted between `load_show` and the first save
  after it no longer stops that save; `fsck` and the next load report it.
- **Alternatives.** Sharing the repository's cache with every workspace (decision 9's wording)
  was rejected here: history walks would then fill the repository cache through
  `show_at`/`parts_at`, the per-workspace bound of 512 entries would no longer hold, and the
  decode counts that tests pin per workspace would change. Checking only the changed documents
  was rejected: rules across documents (forms against their set, placements against the cast,
  paths against both sets) need the unchanged documents decoded, and an incremental model check
  would need its own equivalence proof.

### Addendum 2026-11-29: a one-spot save looks up what it did not change instead of rebuilding it

After the digest cache and the seeded commit check, a one-spot save at 300 x 1,000 still took
80 to 94 ms on files: work that grew with the number of sets, spread over the encode diff,
the canonical check, the commit check's whole-show validation and the file commit. Every check
still runs on every save; what changed is how much of the show each one walks again.

- **The canonical check builds only the groups it names.** `document_groups(show, only=)` and
  `encode_documents` build just the groups that name one of the paths (sets by folder,
  transitions and show-level documents by path), exactly the groups the whole list keeps for
  those paths. The check built 3,002 groups at 300 x 1,000; it builds at most 2 now, and none
  when the base show was seeded.
- **A group is looked up before it is built.** Document groups moved to
  `document_grouping.py`. A group's cache key now names its kind, folder and source identities
  (`("set", folder, id(set))`, `("forms", folder, ids)`, `("paths", folders, id(spec))`), so
  `group_probes()` lists each key and its sources cheaply and the cache builds a group (paths,
  encoder) only on a miss. Entries keep their paths for the digest comparison. The identity
  check on every source is unchanged, and the paths follow from the kind and folder.
- **Checks cached on the frozen object they read.** Pydantic runs a nested model's
  after-validators again each time a show is validated, and the commit check validates the
  whole show. A form's repeated-member answer is a `cached_property` on the form, as the
  transition key check already was. The cast check is cached per set by identity: a set keeps
  an `IdentityMemo`, a weak reference to the cast object it last passed against, and skips its
  walk for that very cast; another cast object, equal or not, walks it again. Sets and casts
  are frozen, so the answer cannot go stale. The memo keeps nothing alive. A deep copy, a
  pickle, `replace()` and the library's `model_copy()` start with an empty memo; a plain
  `copy.copy` of a set, and pydantic's `BaseModel.model_copy` called past the library's
  override, share the memo object with the original, which is harmless, since their fields
  are the original's.
- **A transaction diffs only the paths it names.** A path the changes do not name keeps its
  digest, so the changed paths are the named paths whose digest differs; the transaction
  lists those and passes them to `require_valid_digests`, which diffs whole trees only when no
  caller names them.
- **A file commit reuses the parent tree its backend just read.** `FileBackend` remembers the
  digests of the last tree it read, per show (`RememberedTrees`, four shows), and reads the
  parent's record for the unsent-blob check only when the parent is not that revision. A
  landing is not remembered. A landed record never changes and is verified when read. Every
  blob outside those digests is still freshened and verified. Damage to the parent's record
  that lands after the backend last read that tree is now found by `fsck` and the next read,
  not by the commit: through a repository, that read is the transaction's own, moments before
  its commit; a direct `FileBackend` caller that read the tree earlier widens the window to
  that read. The new revision's record holds its whole tree and needs nothing of the parent's.
- **Constant factors.** `ReadOnlyMap` answers `in`, `get`, `keys`, `items`, `values` and `==`
  from its dict instead of `Mapping`'s per-key `__getitem__`; the stale-form check reads the
  form a member stands on from the set's spot index; a commit's 6,000 blob digests are matched
  against the ID pattern through `map()`, walked one by one only to name the first bad one.
- **Left as they were.** `require_storable` (three calls of about 1 ms each at 300 x 1,000,
  spread over regex checks, the orphan scan and two counters; a memo per show would save only
  the base show's call), `require_placed_forms` (about 1.3 ms, per listed form), the folder
  checks over the whole tree (about 3 ms together) and the decode cache lookups of the commit
  check (one per document, about 3 ms) still walk the whole show. Checking only the changed
  documents in the commit check stays rejected: a stored tree is not guaranteed to have passed
  every rule, so an incremental check would trade a rule for speed.
- **Memory.** Per set, an `IdentityMemo` of one slot (40 bytes) and, once checked, one weak
  reference (80 bytes); per form, one cached bool; per file backend, one frozenset of digests
  for each of four shows: 0.5 MB for the 6,000 digests at 300 x 1,000, plus 0.6 MB of digest
  strings once no tree shares them. A cache entry gains a tuple of its paths, which its key
  held before.
- **Numbers** (X2 bench, `one_spot_save` rows, cap shows rebuilt untimed for each head's
  library digest; min of rounds (median), Apple M4, 1-minute load beside each). At 300 x 1,000,
  files: session 66.8 ms (70.3) and reopened 61.2 ms (61.5) at load 3.1 to 3.8, against 93.6 ms
  (100.5) and 97.7 ms (99.4) at the base at load 4.4 to 5.0; memory 38.5 ms (41.6) against
  67.4 ms (68.6). At 5,000 x 60, files: session 53.0 ms (59.9) and reopened 64.0 ms (66.5)
  against 66.6 ms (77.6) and 105.2 ms (140.8); memory 42.4 ms (55.7) against 65.1 ms (65.3).
  At 300 x 60, files: session 12.7 ms, reopened 14.8 ms. With four busy processes beside the
  bench (load 5.5 to 7.9) the cap rows measured 56.2 to 89.1 ms. What is left at 300 x 1,000,
  files (unprofiled timers per phase, load 5): the commit check 20 ms, of which the decode 14
  (whole-show validation 4, one cache lookup per document the rest); the encode diff 14, of
  which `require_storable` and the 3,002 lookups most; the stale-form check 6; the file commit
  13 (six full flushes about 10 of it); the tree read 4. At 5,000 x 60 the floor is the
  changed set itself: encoding its 5,000 placements takes 19 ms and decoding them again in
  the commit check 22 ms, beside the 13 ms file commit.

### Addendum 2026-12-04: a save through a new workspace reads the documents the load decoded

The seeded commit check left one cold path. Load through workspace A, edit one spot, drop A,
then `save_show` through a new workspace B on the same repository: B checks that the base
revision's stored documents are canonical, which needs the base show, and B decoded that whole
tree through its own empty cache. Measured with the loading workspace dropped (reopened
`FileRepository`, min of rounds, Apple M4): 342 ms at 300 x 60, 7,325 ms at 300 x 1,000 and
7,540 ms at 5,000 x 60, against 19.8, 61.9 and 95.0 ms through the loading workspace.

- **Decision.** A workspace's decode cache reads through the repository's decode cache. On a
  miss in its own cache, it takes the document `load_show` seeded the repository's cache with,
  while that document's objects live, keeps it as its own entry with the seed's weight, and
  counts no decode. Only a document no live seed holds is decoded. Both caches decode in the
  current format's ID context, and a key names the path, the digest and the digests of every
  document the decode reads with it, so a seed is exactly what the miss would decode. A base of
  an older format version is migrated without the cache, and a layout-1 base is read from its
  migrated view, so neither reads a seed.
- **What it does not do.** The workspace never writes to the repository's cache and never takes
  the documents that cache decoded itself (commit-check decodes). History walks through
  `show_at` and `parts_at` therefore add nothing to the repository's cache, and each workspace
  keeps its bound of 512 entries. A workspace's decode count changes only by the documents a
  live load seeded, which it takes instead of decoding. A test that counts every changed document
  (`events_since`) reads through a repository object of its own; on the designer's repository
  object the same walk decodes 1 of the 4 changed documents. This answers the three reasons the
  addendum of 2026-11-29 gave for rejecting a cache shared outright. Seeds stay weak: the
  workspace holds strongly only what it would have decoded and held anyway, and once both
  workspaces and every show are dropped the repository's cache keeps no seed.
- **Work.** At 6 x 8, 40 x 12 and 6 x 80 (spots x sets) a one-spot save through a new workspace
  decodes 3 documents instead of 28, 40 and 244: the base version of the changed set (the
  edited show replaced its objects, so its seed was freed), the new version in the commit check,
  and the show.json format check. It reads 5 distinct blobs: the 4 of the seeded commit check
  and the base version of the changed document. `tests/unit/show/test_new_workspace_save.py`
  counts both.
- **Stored bytes and refusals unchanged.** Through the loading and a new workspace, a save stores
  the same revisions (IDs, parents, changed paths) and head bytes, or refuses with the same
  error, code, message, hint and context and lands the same revisions, on a canonical base, a
  base with a non-canonical document (which still gets its normalizing revision first), a
  layout-1 base and an older-format base (the v0.2.0 fixture), each current and stale. A save
  with no live loaded show decodes the base itself, stores the same bytes, and leaves no seed.
- **Behaviour change.** A document blob damaged between `load_show` and a save through another
  workspace no longer stops that save, as it already did not through the loading workspace;
  `fsck` and the next load report it.
- **What is left.** The new workspace still assembles and validates the whole base show from the
  cached documents, and decodes the base version of each changed document: one 5,000-spot set
  takes about 35 ms to decode. Skipping that decode would need the canonical check to run on the
  changed documents' bytes without the base show.
- **Numbers** (`strict_save.py`: reopened `FileRepository`, load through A, one-spot edit, A
  dropped, save through B; min of 3 rounds at 300 x 60 and of 2 at the caps; Apple M4, 1-minute
  load 5.5 to 6.4 with other work running). Through the loading workspace, then a new one:
  19.9 ms and 26.4 ms at 300 x 60 (384.3 ms before), 86.4 ms and 111.4 ms at 300 x 1,000
  (7,324.5 ms before), 78.7 ms and 133.1 ms at 5,000 x 60 (7,540.5 ms before).

### Addendum 2026-12-05: a one-spot save checks and lists only what it changed

The 2026-12-04 save still walked every set twice: the commit check decoded and validated the whole
show it left, and listing the save's changes probed every document group and checked every set's
forms. At 300 spots by 1,000 sets those passes took 37 ms of a 37 ms session save.

- **Commit check from the base.** A workspace records the show it decodes from a current-format tree
  with its repository, weakly, by show and revision (at most 16). When a commit's base revision is
  still held that way and the commit changes only set, role, forms and paths documents of listed
  sets, keeping every set's ID and form IDs, the check takes the base's sets, forms and paths, reads
  the changed sets and pairs, and re-checks only what they can affect: placements against the cast
  and the forms each lists. It skips the orphan scan, and require_storable when a landed check found
  the base revision storable. Any other commit, and any refusal met on the way, decodes the whole
  tree, so refusals stay the whole decode's own.
- **Changes from the base.** Seeding the encode cache at load reports whether the stored show
  documents are exactly the show's encoding; load also checks its sets list only forms they place.
  The workspace remembers such a show and marks its revision canonical. A save of a show edited from
  it compares the two by identity, encodes the groups of the replaced sets, forms and paths, deletes
  forms and paths documents left without a source, and checks the placed forms of the sets those
  touch. A replaced show-level field, a set added, removed, moved or renamed, an unstorable form or
  path, or any fault falls back to show_changes().
- **Folder index.** The repository counts the paths naming each set key, case folding and transition
  folder of each show's head tree (for at most 64 shows, the least recently committed leaving
  first), moves the count along each landed commit, and rebuilds it when a commit starts elsewhere.
  The new-key and case-clash checks read it for the paths a commit adds and writes, with the
  whole-tree checks kept as the reference.
- **Saves after a save.** `save_show` records the show it saved as stored exactly at the revision it
  lands, and the repository hands the show its commit check decoded to the committing workspace,
  which keeps it. A show loaded once and saved again after each edit, with `revision` set to the
  last returned ID, stays on both shortcuts from the second save on.
- **Bounded by the change.** Counted at 12 and 120 sets, a one-spot save decodes 5 documents, checks
  the forms of one set and reads set keys of one path at both sizes (41, 33 and 223 at 12 sets and
  365, 357 and 2,167 at 120 sets before). What stays O(sets) is C-speed bookkeeping: identity scans
  of the sets, forms and paths tuples, the copy of the base's sets and forms, the tree dict copy of
  each transaction, one key-to-position map per decoded base, the font check's scan of stored paths
  and the base revision's role-layout scan for the stale-form check; three saves in a row, without a
  reload, keep the same counts and build no whole-show lookup table.
- **Same verdicts and bytes.** Property tests compare each shortcut with its whole-show path on
  random valid and invalid edits (colliding set IDs and keys, forms naming other sets or repeating
  IDs, placements of spots the cast lacks, deleted and orphan documents, broken JSON, stale forms)
  over canonical, non-canonical, layout-1, stale-form and unstorable bases, and two repositories,
  one with the shortcuts off, over random sessions: same accepts, errors, revision IDs and trees,
  reloading before each save or carrying the saved show. Each correctness guard was removed once to
  see a property fail; registering a saved or checked show under the wrong revision only loses the
  shortcut, which the work counts catch.
- **What is left.** A save through a workspace that neither loaded nor saved the base gets no encode
  shortcut (it holds no exactly stored base) and the commit shortcut only once it has decoded the
  base. Load pays a whole placed-forms check to remember the show as exact: 4.9 ms at 300 x 1,000
  and 0.2 ms at 5,000 x 60, against loads of seconds when the cache is cold. At 5,000 spots the
  changed set itself bounds the save: decoding and encoding its 5,000 placements is about 40 ms of
  40 ms.
- **Numbers** (`session_save.py`, memory backend, min of 7; Apple M4, 1-minute load 2.8 before and
  3.4 after): 300 x 1,000 37.0 ms to 4.8 ms; 5,000 x 60 42.3 ms to 39.8 ms. Files backend at 300 x
  1,000: 55.6 ms to 24.3 ms. `strict_save.py` through the loading and a new workspace at 300 x
  1,000: 61.4 and 84.4 ms to 34.1 and 76.0 ms. Saves after a save, loaded once (`consec_save.py`,
  min of the later saves, load 5 to 10): 300 x 1,000 54.8 ms to 8.5 ms in memory and 96.9 ms to 35.0
  ms on files; 5,000 x 60 78.2 ms to 69.2 ms. A new workspace's save at 300 x 60 (`strict_save.py`,
  min of 9): 28.1 ms to 20.7 ms.

### Addendum 2026-12-05: paths are stored with their destination set's counts

A decode gives each stored paths document its destination set's counts, whatever the document
holds. A save of a show whose `TransitionSpec` counts differed from its destination set's (a set's
counts edited, its incoming paths left alone) stored the spec's own counts, so the saved revision
was not the encoding of its own decode. The saving workspace still marked it canonical: a later
save there, from a reload, wrote the re-encoded paths inside its own revision. Any other workspace
wrote a normalizing revision before its change. The P2 reviewer's stress run found 22 such
revisions; a rerun over 6 seeds, the four base kinds and 1 or 3 threads found at least 18
library-written revisions that were not canonical and 9 normalizing revisions on top of them (its
check stops a worker at the first wrong mark), and none after the fix.

- **Decision.** The paths document is encoded with the destination set's counts, which the
  `TransitionSpec` contract already states it equals. Every save then stores exactly the encoding
  of what a decode of it returns, so the canonical mark that saves and loads set is true by
  construction. The canonical check, the normalizing rule and decoding are unchanged: a stored paths
  document with other counts is still not canonical and is still normalized once.
- **Cost.** The encode cache keys a paths group on its folders, the spec's identity and the
  destination counts. Listing a whole show builds one set-to-counts map when it probes paths, beside
  the key map it already builds. A save listed from its base also re-encodes the kept paths into
  each set whose counts the edit changed: O(changed sets), reading the base's lookup only then, and
  ordered as the show stores them by one identity scan of the transitions tuple, only when such a
  path exists.
- **Bytes.** Unchanged for every save whose paths carry their destination counts. A save with other
  counts stores the destination counts in its paths document, the bytes the normalizing revision
  used to write later. That normalizing revision no longer lands, so the revision count, and the IDs
  of later revisions, change in that case only.
- **Refusals.** Unchanged, except one moment: a set whose counts exceed `MAX_COUNTS` and that has a
  stored paths entry into it is refused by the encoder, with SchemaError
  `TransitionSpec rejects 1 field(s): counts`, before the commit check would refuse it.
- **Checks.** Both session properties now require, after every save, that the saved revision stores
  its own decode's encoding and that a save after a save lands as one revision whose parent is that
  save. Reverting the encoder, dropping the re-encode of recounted paths, keying paths groups
  without the counts, or listing recounted paths out of show order each fails a test.
- **Numbers** (`session_save.py` and `strict_save.py`, min of 7 over three alternating passes, load
  3.8 to 38): 300 x 60 memory session 2.7 ms before and 3.3 ms after, a quieter rerun (min of 15,
  load 5.8 to 7.4) 2.8 ms and 2.7 ms; new workspace 17.3 ms and 19.6 ms, rerun 20.0 ms and 16.7 ms.
  300 x 1,000: memory session 4.9 ms and 4.7 ms, files session 21.6 ms and 19.9 ms, new workspace
  74.6 ms and 70.5 ms. Every difference is within the spread between passes.

### Addendum 2026-12-05: a cold load reads each blob once and keeps its encode check

`load_show` on a reopened repository took 422 ms, 8.26 s and 9.77 s at 300 x 60, 300 x 1,000 and
5,000 x 60 (`cold_load.py`, min of 5, 2 and 2, load 2.2 to 2.9). In profiles, 35% to 51% of it was
the encode seed, which encodes every document to learn whether the stored tree is exactly the show's
encoding; the rest was the decode, more than half of it model validation in the choreography models.

- **Seed by held bytes, else by digest.** The seed compared each group's encoding with the stored
  bytes, looked up again through the workspace's blob cache. Past that cache's 64 MiB, at 300 x
  1,000, it re-read and re-hashed about 4,000 blobs: 10,006 blob reads for 6,004 documents.
  Comparing the digest of each encoding with the tree's digest instead fixed that, but hashing every
  encoding is a net win only past the cache: alone, it took a 300 x 60 cold load from 421.3 and
  419.6 ms to 423.9 and 428.2 ms (min of 7, two passes), and 300 x 1,000 from 8.31 s to 8.01 s. The
  seed now compares an encoding with the blob bytes the workspace still holds, which the load read
  and checked against their digest, and hashes it only when its blob left the cache: no hashing
  below the budget, no re-read above it. Either way it records the same groups and reports the same
  exactness, since equal checked bytes and equal digests both mean the stored bytes, as every other
  digest comparison of the encode cache assumes.
- **Line scan.** `dump_dumped_json` found its longest line by splitting the text into one string per
  line, about a third of each dump. It now reads the newline positions of the encoded bytes in one
  vectorized pass. A line is never shorter in bytes than in characters, so the slow path runs
  whenever it did, and also for non-ASCII lines near the cap; both paths write the same bytes. A
  document of at most `MAX_INT_DIGITS` bytes skips the scan, whose fixed cost (about 4 us) exceeds a
  short split. Every save's encode gains too.
- **Role documents.** Splitting and joining role documents sorts each role's fields once, builds the
  placement-order set once per role, and checks a row's fields with one subset test. Refusals keep
  their messages and contexts.
- **Kept at load: the encode check (ruled 2026-12-05).** The check is 37% to 42% of a cold load.
  Recording groups unchecked and checking them when a save first asks would remove that from the
  load, but a save's changes and its normalizing revision need every group's verdict, so the first
  save after a load would encode the whole show and a one-spot save after a load would no longer
  touch only what it changed, which the 2026-12-05 one-spot save addendum promises and its counting
  tests pin. The controller ruled for that promise: the check stays at load. Options not taken:
  deriving the verdict from the decode costs as much as encoding (the stored text must equal the
  canonical text of its parse, and the model's dump must equal that parse, value for value and type
  for type); persisting the encode cache's checked contents, or a per-revision mark that a revision
  is canonical under encoder version N, in a sidecar outside the tree would keep bytes and revision
  IDs and save the 37% to 42%, at the cost of a new trust boundary, since a forged or stale mark
  would make the first save skip a normalizing revision it owes; and a type-strict
  dump-against-parse comparison in the compiled core, outside this lane's files.
- **Counted.** At 12 and 120 sets, a cold load reads each document's blob once, plus at most four
  version checks of show.json; parses and encodes each document once; validates each set, form and
  paths document once; hashes no encoding whose blob the workspace holds, and each other one once.
  Reading every document twice failed the read count before, and hashing every encoding the hash
  count. A test-only seed comparing bytes stores the same revisions, trees and refusals over load
  and save sessions on every base kind.
- **Numbers** (same drivers, before and after alternating, load 2.1 to 2.9): cold load 420.1 ms to
  393.2 ms, 8.24 s to 7.49 s and 9.77 s to 9.14 s. `load_edit_save` reopened, 300 x 60: 503 ms to
  481 ms. The P1 and P2 save rows do not move beyond their spread: 300 x 60 same and new workspace
  13.7 and 20.8 ms to 14.0 and 19.1 ms, files session 11.0 to 9.8 ms, memory session 2.7 to 2.5 ms;
  300 x 1,000 files session 20.0 to 21.6 ms.
- **What bounds the load now.** The seed is 42%, 37% and 37% of the load at the three sizes (168 ms,
  2.84 s and 3.40 s): mostly pydantic's dump of each model and the JSON text, in Rust and C. The
  decode is the rest: model validation with the validators of the set, placement and path models,
  the strict JSON parse and the blob reads, each blob read once and hashed once.

### Addendum 2026-12-06: whole-show validation lists placed spots once and reads each number once

`validate_show` took 1.37 s, 24.2 s and 102.4 s at 300 x 60, 300 x 1,000 and 5,000 x 60
(`validate_whole.py` shows, min of 3, 1 and 1, load 1.8 to 2.1). Two show-side costs grew faster
than the show:

- **Placed spots.** `compile_issues` listed both sets' spots again for every cast spot it checked,
  so each transition cost spots squared: 36,000 `Set.entity_ids` calls at 300 x 60, and at 5,000
  spots two 5,000-item lists per spot, about 50 million list items per transition. It now builds
  the set of spots placed in both sets once per transition and keeps the cast order of its issues.
- **Non-finite search.** Each set was searched for infinite and NaN numbers by both transitions that
  reach it, then the whole show again for the NOT_FINITE issues, by a generator that built a field
  path for every number. A `NonFiniteScan` now answers with a plain recursive search and remembers
  its answer for each model it was asked about; one scan serves a validation's transition skips and
  its whole-show search, so each set and paths document is read once. `non_finite_issues` builds
  field paths only after the search finds something, so its issues, order and cap are unchanged. A
  model is frozen and the scan keeps each model it answered, so a remembered identity cannot be
  reused by another object while the scan lives. `revalidate` uses the search with a fresh scan per
  call, skipping the parts shared with the earlier show as before; `has_non_finite` had no caller
  left and was removed.
- **Proved the same.** A test-only reference keeps the earlier functions. Property tests compare
  `validate_show`, each transition's skip and issues, `validate_paths`, the non-finite issues and
  `revalidate` with it, on seeded shows after random edits (pins, forms, unknown and faced spots,
  counts mismatches, negative and infinite counts) plus non-finite placements, path rows and
  transition counts, a NaN flood past the 100-issue cap, a set added after the earlier show's last
  one, and spots following an unknown route. Reversing the compile loop, and skipping mappings,
  sequences, model fields, inline numbers or a remembered answer, each fail them. A unit test sets
  each float field kind of every public model's example to NaN, an infinity or a numpy float and
  compares the scan with the full search; ignoring float subclasses fails it.
- **Counted.** At 12 and 120 sets the number of `Set.entity_ids` calls does not depend on the cast
  size (91 at 12 sets for 6 and 24 spots; 201 and 597 before), and a clean show's numbers are each
  read once by the search, plus the counts checks' own reads (1,050 reads for 1,027 numbers at 12
  sets; 1,898 before).
- **Numbers** (before measured with the reference in the same process, alternating; load 1.8 to
  2.4): `validate_show` 1.37 s to 0.76 s, 24.2 s to 14.0 s and 102.4 s to 13.4 s. Storage bench
  `test_validate_show[300x60]` 1,379 ms to 773 ms. `test_revalidate[300x60]`, a like-for-like pair
  at load about 2: 3.40 ms before, 3.19 to 3.26 ms after. At the caps the runs had different loads:
  12.0 and 63.1 ms after at load about 2, against 12.2 and 88.9 ms before at load 4.5; neither
  pair shows a regression.
- **What bounds validation now.** The engine's compile of each spot's path: `compile_entity` is
  about 70% of a 300 x 60 profile and 68% at 300 x 1,000, one call per placed spot per transition,
  outside the show package. The non-finite search is about 10% (1.35 s at 300 x 1,000 and 1.32 s
  at 5,000 x 60, one pass over every model); a search that reads each model's fields with one
  `attrgetter` call took it to 0.89 s and 0.85 s in a trial and is left out for its small share.
  The rest of `validate_show` is about 5%.

### Addendum 2026-12-06: encoding makes no comparison that returns an array

The nightly storage fuzz run of 2026-12-06 (run 47650411461, main `bd52456d`) stopped
`test_cached_documents_equal_a_fresh_encode_after_random_edits` at libFuzzer's 2,048 MB limit
after about 4,900 inputs: RSS rose from 329 MB at 596 inputs to 1,597 MB at 4,096, about 0.36 MB
per input. Two other targets that encode shows grew the same way:
`test_named_documents_equal_the_whole_encode_filtered` to 1,104 MB and
`test_repository_saves_equal_a_fresh_encode` to 1,136 MB. The crash and stateful targets stayed
at 329 MB. The run of 2026-12-05 (`9b8e1b8d`) held every target at 339 MB.

- **Cause.** Atheris replaces each `<`, `<=`, `==`, `!=`, `>` and `>=` in instrumented code with a
  call of its native `_trace_cmp`, which returns `PyObject_RichCompare`'s new reference as a
  pybind11 `handle`; pybind11 adds a reference to a returned handle, so every comparison result
  stays alive. Bools are immortal, so that costs nothing for them. The 2026-12-05 line scan of
  `dump_dumped_json` compared the encoded bytes with the newline as a numpy array, `array ==
NEWLINE`, which returns a new array the size of the document: every dumped document longer than
  `MAX_INT_DIGITS` bytes leaked one such array under the fuzzer, and nothing without it.
- **Fix.** The scan calls `np.equal`, a function call atheris does not hook, so the array is freed
  as before. The bytes, revisions and refusals are unchanged: the same ufunc runs either way.
- **Kept that way.** Regression tests route every single comparison of the loaded `e8s.show` and
  `e8s.core` modules through a hook that keeps each result that is not a singleton (a bool,
  numpy's two bool scalars or NotImplemented), as atheris does. One encodes, compares through an
  encode cache and saves a show over 12 edits; the others run the fuzz target's own check over a
  chain of every edit it generates (moves, title, extensions, form lock, paths, sets added,
  removed and reversed, rebuild, revert), for three seeds, with distinct and colliding identities
  and both cache sizes. The hook must keep nothing. Before the fix it kept 202 to 485 arrays per
  test; after it, none, and the encodings equal those of the code without the hook. Routing all
  139 loaded `e8s` modules, `e8s.choreo` and `e8s.geo` included, over twelve such chains kept none.
- **Bisected and measured** on macOS with atheris' own bytecode instrumentation and a pure-Python
  stand-in for its native side that adds the same extra reference; atheris installs on Linux
  x86_64 only, so real atheris was not run. RSS of the first target at the first and last random
  input: `9b8e1b8d` 122 to 125 MB, #201 113 to 117 MB and #204 112 to 114 MB over 400 inputs each;
  #205 113 to 245 MB over 400; `bd52456d` 113 to 454 MB over 1,000; the fix 113 to 116 MB over
  1,000. Without the extra reference, `bd52456d` stays at 112 to 117 MB over 1,000. After the fix
  no comparison anywhere in `e8s` returns anything but a bool on any of the six fuzz targets
  (1,000, 400, 400, 400, 200 and 400 inputs). The real proof, the next nightly storage fuzz run
  after this merges, is still pending.
- **What would change our mind.** An atheris release that returns its comparison result without
  the extra reference would make the rule unnecessary for the fuzz run, but the test stays: any
  comparison hook that keeps results would hit the same array.

### Addendum 2026-12-06: validation compiles with the caller's motions

A stored show keeps only a custom row's motion name and parameters, so `validate_show`,
`compile_issues` and `revalidate` reported `UNKNOWN_REF` for every registered user motion: they
built their engine with the default motions (ADR 0027, Context fact 4). Lane P made ADR 0027's
decision 12:

- **The keyword.** `validate_show`, `validate_paths`, `compile_issues` and `revalidate` take a
  keyword-only `motions: MotionRegistry = DEFAULT_MOTIONS`, and so do the helpers between them and
  the engine (`whole_show_checks`, `transition_issues`, and revalidate's per-run state). Each
  transition's engine is built once with it, as before; no registry is built, stored or hashed.
  `validate_paths` is a top-level public name too, so the API snapshot changed for three names:
  `validate_show`, `validate_paths` and `revalidate` (`compile_issues` is not in the snapshot).
- **Unchanged by default.** With the default registry every report equals the test-only reference
  of the earlier code, issue order and fields included, on the seeded shows and random edits of
  the revalidation property, with and without custom rows. A name the registry lacks still reports
  `UNKNOWN_REF` with the same code, place and message; its hint lists, or suggests from, the
  registry passed. A motion that raises a non-library exception while compiling still escapes as
  raised, since the compile loop catches only `E8sError`.
- **Revalidation.** `revalidate(previous, before, after, motions=m)` equals
  `validate_show(after, motions=m)`, order included, when `previous` is
  `validate_show(before, motions=m)`; a property test checks it over random edits that add,
  change and drop custom rows naming a registered motion, one that returns too few samples at
  compile and an unregistered name.
- **Proved wired.** Dropping `motions=` at any of the ten places in the chain (the engine built
  in `compile_issues`; the calls in `validate_paths`, `transition_issues`, `whole_show_checks`
  and `validate_show`; revalidate's per-spot recompile, its whole-transition check, its
  full-validation fallback and both of its run builders) fails the unit tests and, separately,
  the property test. A counting test builds one engine per transition, each holding
  the registry passed, and no `MotionRegistry`.

### Addendum 2026-12-06: the race tests cancel pytest's hang dump

- **What happened.** CI run 46597968876 (windows-2022, `slow`, Python 3.14.10) lost worker gw3
  in `test_one_winner_creating_in_place` with `Windows fatal exception: access violation`. The
  line is printed inside the per-test hang dump that `faulthandler_timeout = 60` arms, which had
  started on that test's eight racing threads. An earlier dump in the same session shows
  `test_one_winner_without_hard_links` also ran past 60 s. It happened once; the rerun passed. It
  is not reproduced locally: no Windows runner is at hand, and the slow race tests on macOS never
  crashed.
- **Reading.** The dump walks every thread's frames from a watchdog thread without holding the
  GIL. The race tests run 200 trials of 8 threads that create, rename and delete files, so frames
  are made and freed while the dump reads them. The log points at the dump, not the commit path:
  the dump broke off mid-line in racer Thread-2793's `_check_manifest` frame, and the fatal
  handler's own dump, which follows, shows that thread already past it, in `make_folder`; no
  thread there is marked as the current thread, which fits a fault in the watchdog, a thread
  that runs no Python code. A reread of `durable_io` and `durable_reads` found each descriptor
  closed once on every path; that only supports the log, it does not rule out a fault elsewhere.
- **Decision.** Both race tests request the `no_hang_dump` fixture, which cancels that test's
  dump and changes nothing else. Without the dump, the tests' own bounds (a 60 s barrier, then a
  300 s join for each of 8 racers) could run past CI's 30-minute `slow` job, which would then be
  cancelled with no test named. So both tests also carry pytest-timeout's
  `timeout(600, method="thread")`: its timer thread holds the GIL, then ends the process. Under
  pytest-xdist, as CI runs these tests, only the test's name is printed, as
  `worker 'gw0' crashed while running ...`; the stacks are printed only in a run without workers
  (`-n 0`).
- **The 600 s fits the job.** `nox -s slow` runs, for each of two seeds, a parallel run and then
  a `slow and timing` run with `-n 0`. On the green windows-2022 run 47620347310 (job
  145989824846, 1,140 s in all): setup 85 s, seed 1 parallel 395 s, seed 1 timing 139 s, seed 2
  parallel 378 s from +624 s, seed 2 timing 131 s. Seed 2's race tests start at +718 s and +799 s,
  so a hang is named by +1,318 s or +1,399 s, under the 1,800 s job. In the crash run the second
  race test starts near +825 s and would be named near +1,425 s, a margin of at least 375 s. A
  Windows race takes about 100 s. No trial count, timeout or assertion changed. Every other test
  keeps the 60 s dump.
- **Tested.** Throwaway pytest processes run with a 1 s dump. A test that sleeps 2.5 s writes
  `Timeout (0:00:01)` to stderr without the fixture and nothing with it; a no-op fixture fails the
  second check. A test whose two threads wait forever, with the fixture and a 2 s thread timeout,
  exits non-zero within 20 s, names the test and writes no dump; without the timeout mark it hangs
  until the 60 s subprocess bound fails it. Two more tests fail if either race test drops the
  fixture or the timeout mark. Locally, both race tests run under a 1 s dump with no dump written
  (8.0 s and 4.7 s). Under pytest-xdist, a hung test with the mark is reported as
  `worker 'gw0' crashed while running 'test_hang.py::test_racers_hang'`.
- **What would change our mind.** A crash in a race test with the fixture in place, or an access
  violation outside any dump, points back at the commit path or the interpreter, and is
  investigated there.

### Addendum 2026-12-06: each descriptor a stored read opens is closed exactly once

`opened_capped` closed its descriptor in an `except BaseException` that also covered `os.fdopen`.
Once `os.fdopen` has built a file object, that object owns the descriptor: when wrapping it fails,
`io.open` closes it, and an interruption that drops it closes it in its finalizer. The handler then
closed the number a second time. With no other thread the second close raised `EBADF`, which hid
the original error (a `MemoryError` or a `KeyboardInterrupt` came out as `OSError`); with another
thread, it could close a file that thread had just opened under the same number. `_open_regular`,
which `has_same_bytes` uses, had the opposite gap: `os.fdopen` sat outside its `try`, so a failure
before a file object existed leaked the descriptor.

- **Rule.** A descriptor passes to its file object at a C boundary, never through Python code that
  could be interrupted between. Both opens go through `durable_reads.opened_checked`, which calls
  `open(path, "rb", opener=...)`. The opener opens the file without following links, runs `fstat`
  and the caller's check in its own `try`, closes the descriptor if either raises, and returns it.
  From that return on, `FileIO` owns the descriptor: its own error path, `io.open` closing the
  file it built, or the finalizer closes it, once. No code closes a number after the hand-over,
  and none looks a number up again to decide.
- **Rejected.** Catching `os.fdopen`'s exception and closing the descriptor (the obvious fix) still
  closes twice when the failure comes after the file object exists. Closing it only while `fstat`
  still names the opened file was tried first: an opcode-injection harness found no double close,
  but another thread reading the same file can get the freed number in between, and concurrent
  reads of one blob are common. Building `io.FileIO` and `io.BufferedReader` by hand leaves one
  instruction where the raw file exists but is not yet bound.
- **What is left.** An interruption between `os.open` returning and the opener's `try` leaks the
  descriptor, as the same window did before. Injecting an exception at every bytecode of both
  opens (Python 3.14, `sys.settrace` opcode events) gives no double close and 4 leaks each, all in
  that window or at the opener's `return`, which runs no periodic check; the earlier code gave 1
  double close and 3 leaks for `opened_capped` and 45 leaks for `_open_regular`.
- **Changed.** The returned file object's `name` is the path, not the descriptor number; no caller
  reads it. On POSIX, `FileIO` marks a descriptor from an opener non-inheritable itself, though
  `os.open` already did: about +1 us per read (+0.9 to +1.8 us, +4% to +9%), so +9 to +18 ms on
  a 10,006-blob cold load, measured at load average 4. The `os` calls of a read are unchanged.
- **Tested.** Recording `os.open`, `os.close`, `os.fstat` and both ways a file object is built
  (`open` with an opener, `os.fdopen`), each path of both opens ends with every descriptor closed,
  by `os.close` once where no file object took it and never where one did: refused by lstat (no
  open), refused by the descriptor's `fstat` (one close), the build failing before the opener runs
  (no open), failing after it took the descriptor, an interruption that drops the built object,
  and success. The same cases run against the earlier code fail with `EBADF` for the two failures
  after the build and leak in `_open_regular`. A test-only copy of the earlier code is the oracle
  for every refusal (symlink, missing, folder, FIFO swapped in after the lookup, too large at caps
  around the size) and every success: same exception type, errno, message and cause, or the same
  bytes.
- **Counted.** A read that succeeds makes one `os.open`, one `os.fstat` and no `os.close`, as
  before. To keep `durable_reads.py` under the 500-line cap for show modules, the lstat identity
  helpers, `has_same_bytes`, `_open_regular` and `file_pieces` moved to `file_compare.py` first,
  with no change in behaviour.

### Addendum 2026-12-06: each descriptor an asset write opens is closed or handed over once

`FileAssetStore.put` opened its temp file with `tempfile.mkstemp`, and its in-place file (where
the file system has no hard links) with `os.open`, then built the file object with `os.fdopen`.
When that build failed before a file object existed (an audit hook, a `MemoryError`, a signal
handler raising at the call), no code closed the descriptor. There was no double close, since
neither handler called `os.close`, but on Windows the leaked handle made the cleanup's
`unlink` raise `PermissionError`. That error replaced the original one, and the temp file, or an
empty asset under its final name, stayed behind.

- **Rule.** A write's descriptor passes to its file object at a C boundary, as a read's does.
  `_create_in_place` calls `open(path, "wb", opener=...)`; the opener calls `os.open` with
  `CREATE_FLAGS` and `ASSET_FILE_MODE`, sets a flag that the file was created, and returns the
  descriptor. `FileExistsError` before the flag is set still means another writer stored the
  asset, so the write returns; any failure after it removes the file and re-raises.
  `_link_from_temp` calls `open(temp_dir, "wb", opener=...)`; the opener calls
  `tempfile.mkstemp` unchanged and keeps the name for the `finally` that removes the temp file.
  From the opener's return on, only the file object closes the descriptor, and the cleanup runs
  after the `with` has closed it.
- **Rejected.** Keeping `mkstemp` outside and closing its descriptor in an `except` around
  `open(descriptor, "wb", closefd=True)` closes twice when the failure comes after the file object
  exists, which `io.open` already closed. Generating the temp name in the opener needs
  `tempfile`'s private name sequence; calling `mkstemp` inside the opener keeps its names, flags,
  mode 0o600, retry count, Windows retry on `PermissionError` and audit event with no private
  name. `tempfile.NamedTemporaryFile(delete=False)` also hands over at an opener, but its name
  reaches the caller only after it returns, so an interruption there leaves the temp file.
- **What is left.** An interruption between `os.open` returning and the opener's `return` leaks
  the descriptor: inside `mkstemp`'s own returns for the temp file, before the flag is set for
  the in-place file. Only the periodic check right after the `os.open` call can run a signal
  handler there; the rest is reachable only by a tracer. Injecting an exception at every
  bytecode (Python 3.14, `sys.settrace` opcode events, the write functions plus `mkstemp`)
  gives no double close in either form. With hard links: 12 leaks, 7 in `mkstemp` and 5 in the
  opener, against 20 before (7 in `mkstemp`, 13 up to the end of `os.fdopen`, 6 of them masked).
  Without: 17 against 28; the in-place file's leaks fall from 8 to 5, and each still leaves an
  empty asset, as before. Both forms leave the temp file when the injection lands in the `with`
  exit call (4 each) or in the `finally` itself (12 now, 6 before: the `if temp_name` test adds
  instructions, none with a periodic check).
- **Changed.** The file object's `name` is the temp folder for the temp file and the asset path
  for the in-place file; no code reads it. On POSIX, `FileIO` marks a descriptor from an opener
  non-inheritable itself, one system call per file: creating, writing one byte, closing and
  removing a file took 67.03 us against 66.69 us, +0.4 us (+0.6%), median of 40 batches of
  2,000 at load average 3.3. A put makes one such call with hard links and two without, next to
  two `fsync` calls.
- **Tested.** Recording every descriptor `os.open` returns (`mkstemp`'s included), each
  `os.close`, both ways a file object is built and each `fsync` and `os.link`, with `Path.unlink`
  refusing while a recorded descriptor no file object took is open (as Windows does): every
  descriptor is closed once or taken once, the original exception propagates, and no temp file
  or partial asset is left, for a store, the temp or in-place build failing before or after it
  takes the descriptor, an interruption that drops it, a failing `fsync`, a taken name, no hard
  links, and no hard links with the name taken (zero in-place descriptors). Against the earlier
  code the two failures before the build raise `StorageError` from the refused unlink instead of
  `MemoryError` and leave the files. A test-only copy of the earlier code is the oracle for two
  puts each under stores, no hard links, taken names, `ENOSPC` in the temp and in-place file,
  a failing folder sync, and a read-only `assets/` or `tmp/` folder: same errors (type, code,
  message, hint, context, cause and errno), same opens (path, flags, mode), syncs, closes and
  links, and the same files with the same bytes and modes.
- **Counted.** A put that stores makes 2 `os.open`, 2 `os.fsync`, 1 `os.close` and 1 `os.link`
  with hard links, and 3, 3, 1 and 1 without, as before.
- **Found, not changed.** A linked asset keeps the temp file's mode 0o600, while one created in
  place gets `ASSET_FILE_MODE` (0o644 less the umask). The write keeps both as they were.

### Addendum 2026-12-06: an asset created in place is readable by its owner only

The previous addendum found a linked asset at the temp file's mode 0o600 and one created in place
(where the file system has no hard links) at `ASSET_FILE_MODE`, 0o644 less the umask. Every other
file the repository creates in place already takes `CREATED_FILE_MODE` (0o600) from
`durable_io`, the mode a linked temp file has, since `367075d1`; the asset store, from
`ca3265bc`, was the one exception.

- **Rule.** Every file the repository creates gets the least-privilege mode 0o600, less the
  umask, whether it is linked from a temp file or created in place. `_create_in_place` opens the
  asset with `CREATE_FLAGS` and `durable_io.CREATED_FILE_MODE`; `ASSET_FILE_MODE` is removed. It
  was never a public name and nothing outside `assets.py`, its test file and its fixture read it.
- **Changed.** One behaviour: a new asset written without hard links is 0o600 instead of 0o644.
  Bytes, errors, opens (path and flags), `fsync` calls, closes and links are as before. Files
  already stored are not touched: no migration and no `chmod`.
- **Measured.** `FileAssetStore.put` with `os.link` refused with `EXDEV`, and a linked put beside
  it, on macOS (APFS):

  | umask | linked, before | in place, before | linked, after | in place, after |
  | ----- | -------------- | ---------------- | ------------- | --------------- |
  | 0o022 | 0o600          | 0o644            | 0o600         | 0o600           |
  | 0o000 | 0o600          | 0o644            | 0o600         | 0o600           |
  | 0o077 | 0o600          | 0o600            | 0o600         | 0o600           |

- **Tested.** `test_regression_asset_created_in_place_is_private` runs under the three umasks and
  requires 0o600 for both a linked asset and one created in place (POSIX only); it failed under
  0o022 and 0o000 before the change. The earlier-form oracle of the descriptor tests creates in
  place at 0o600 too, so its sweep still compares every other outcome byte for byte.
- **What would change our mind.** A host that needs group-readable assets, such as a media
  server running as another user in a shared group. That host would widen access at the folder
  level, through its own umask, default ACLs or group ownership, rather than the library
  creating every asset wider than its owner.
