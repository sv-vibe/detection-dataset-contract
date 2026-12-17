# Share stage-specific Pandera schemas and captured inputs

A draft can contain recoverable annotations. A published table must have final splits, unambiguous image ownership and valid pixel corners. Scoring must retain a prediction with unusable geometry long enough to attribute its exclusion. Applying a single strict check everywhere either loses that evidence or admits unsafe inputs.

The existing distribution owns the [column vocabulary](../../src/detection_dataset_contract/columns.py), [CSV projection](../../src/detection_dataset_contract/tables.py), [format conversions](../../src/detection_dataset_contract/formats.py) and Pandera checks. The extra runtime dependencies replace the dependency-free implementation in [ADR 0001](0001-validate-published-datasets.md). This adds no application SDK dependency and avoids importing one consumer from another.

| Boundary | Shared responsibility | Caller responsibility |
|---|---|---|
| Source, draft and review | [Field findings](../../src/detection_dataset_contract/verification.py), row positions, class conflicts, duplicate and clipping rules | Registry, source order, image access, repairs and review artifacts |
| Publication and training | [Inventory and versions](../../src/detection_dataset_contract/inventory.py), [literal rows](../../src/detection_dataset_contract/published.py), background, path and split ownership | Finalization and parent identity, archive contents, path resolution, measured dimensions, required splits and cache integrity |
| Scoring and visualization | [Stage schemas](../../src/detection_dataset_contract/stages.py), [row identity, confidence, geometry and exclusions](../../src/detection_dataset_contract/evaluation.py) | Matching, ranking, thresholds, metrics, backend writes and reports |

The managed layout adds definition v2 and snapshot v4 to the three legacy inventories. The producer verifies archive contents. A consumer compares the complete listing with the declared archives and ordered source identities before accepting the annotations. A malformed managed layout cannot fall back to standalone CSV.

The owner of a read can reuse an immutable capture for the same invocation. Hash the bytes that were parsed, preserve original cells and issue fresh frames for callers that mutate data. Never attach a trusted flag to a mutable frame. Resolve image dimensions only at a boundary that needs them. Require fresh evidence for revised bytes, new media, a changed split, another worker or a persisted cache entry. The [handoff tests](../../tests/test_handoff.py) cover these representations and the [corpus](../../src/detection_dataset_contract/corpus.json) retains v1 examples.
