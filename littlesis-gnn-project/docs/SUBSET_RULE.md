# Pre-registered subset rule (approved by the user 2026-11-27, before any model was trained)

Data: LittleSis bulk data (CC BY-SA 4.0), downloaded 2026-11-27 by Kaggle notebook
`ramiayouni/littlesis-gnn-01-download-audit`
(entities.json.gz sha256 203c6346ad4a4a55d1ea3686fcf3986373c014eee0f28f9de72878b9e64b4f84,
relationships.json.gz sha256 3058f42b1481e3de1b67c4bb07bf1f54c2e5e79f66ae40fef82bf7d19393e36f).

1. Clean: drop self-loops and relationships with a missing endpoint; merge repeated
   relationships into one fact per (entity1, entity2, category).
2. Seeds: every entity tagged `corporate-mapping-project`, `fracking` or `fossil-fuel-industry`.
3. Facts: every non-donation fact (category != 5) with at least one seed endpoint.
4. Primary graph: the 3-core of those facts (repeatedly drop entities with fewer than 3 facts).
   Expected size (notebook 02): 12,843 entities, 60,856 facts.
5. Robustness graph: the 2-core of the same facts. Expected: 27,169 entities, 88,773 facts.

Claims made from this study apply to actors with at least k documented non-donation
relationships in this fossil-fuel influence network, not to all of LittleSis.
