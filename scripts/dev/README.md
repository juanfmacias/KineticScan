# scripts/dev: development experiments only

Nothing in this directory is part of the default recipe (DECISIONS #12–#15), the deployed release
(`kineticscan-v1.0.0`) or `ks-deploy`. Nothing here is run by the default strip or regenerate. Each script:
- deliberately deviates from the default to test one idea;
- has its own spec in `Analysis/LongRead/KineticScan/`;
- marks everything it writes as DEV (its @PG and @CO lines and its JSON).

| script | spec | started | what it deviates from |
|---|---|---|---|
| `confident_window_regen.py` | `Spec_ConfidentWindow_RoundTrip.md` | 2026-12-02 (baseline tag `kineticscan-pre-confwin-dev`) | It regenerates the CpG windows whose original Jasmine 5mC likelihood is within t of either end, from a law for that state. The default keeps every CpG window re-callable (Juan, 2026-11-24). It writes test BAMs only. |

Promoting anything from here into the default needs Juan's decision and a new DECISIONS entry.
