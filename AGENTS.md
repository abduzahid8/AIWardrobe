# AIWardrobe — instructions for AI coding agents

**Mandatory first read** for any changes to the stylist, shop catalog, outfit-maker iOS screen, or visual AI: [docs/STYLIST6_NORTH_STAR.md](docs/STYLIST6_NORTH_STAR.md).

## Single mission
Ship an **excellent, scalable personalized AI fashion stylist** that generates up to 3 truly beautiful, coherent, varied, shoppable outfit directions based on the person's style preferences, actual wardrobe and context — not an application that merely passes backend tests or prints three outfits.

## Mandatory decision order
- Catalog and wardrobe provenance, weather/occasion, pinned anchors, verified currency/budget, auth/quota, merchant availability claims: **hard checks**.
- Understand actual fashion from product PHOTOS; confidence/unknowns explicitly tracked.
- A context-aware **Creative Director** designs 3 differentiated styling directions; the AI must then choose exact authentic SKU products and actually COMPOSE new entire outfits, rather than only rank preassembled combinations. The server independently rechecks the NEW composition against immutable shopping, budget and personal hard gates.
- Judge actual full-outfit product PHOTOS independently; a separate AI editor selects the final best 1–3 from ALREADY verified feasible whole portfolios. Never pad a weak third. See the binding 2026-11-17 evidence in docs/STYLIST6_NORTH_STAR.md.
- A model's `approved` flag is only one piece of evidence. An independently assessed human fashion-quality improvement is required before declaring success.

## Avoid
- Endless one-off product-name regex exclusions as the primary method of improvement.
- Equating `NVIDIA_APPLIED`, HTTP 200, green CI or 3/3 with good taste.
- Calling synthetic unit tests, AI-rater votes, or simulated decks owner acceptance.
- Fabricated stock, prices, price conversions, item photos, merchant permissions or model outcomes.
- Staging/production conflation; newer GitHub SHA does NOT automatically update pinned Supabase staging.
- Promoting Stylist 6 to production without proof of quality, compatibility and safe rollback.

## Evidence and workflow
- Before implementation: state the cross-scenario failure / quality gap and expected measurable correction.
- After implementation: compare SAME user context and same catalog on before/after, inspect ACTUAL product photo contact sheets, run focused + backend/type tests, then stage on exact SHA.
- Primary release acceptance: >=70% S6 wins in >=30 independent human blind S5 comparisons, 3 reviewers, no hard violations, honest shopping and availability, verified iOS generation.
- Human panel and merchant-image rights are release gates, not tasks to fabricate evidence for.
- Preserve all user-uncommitted work, secret isolation, HMAC/JWT/RLS, at-most-once quota and S5 rollback.
- End each session with the actual code/deploy SHAs, evidence, outstanding blockers, and next highest-leverage change.

## Where to work
`backend/stylist6/` (creative/editorial/ranking/critique), `backend/stylist-node/` (cloud compute), `supabase/functions/aiw-stylist6-node-staging/` (isolated staging proxy), `screens/AIOutfitmaker.tsx` and `src/services/stylist6Dev.ts` (client), `docs/reports/` (QA and acceptance).

The north-star specification is authoritative for stylist quality priorities; do not silently remove or weaken its requirements.

## Local iOS Simulator & Metro testing
Reuse the pre-configured local Simulator (where Expo Go and the signed-in session already live) instead of booting a fresh device:

- **Target Simulator**: `iPhone 17 Pro` (`iOS 26.5`), UDID `60B92CCE-C4AB-4067-8B12-E14A35322B27`, running Expo Go (`host.exp.Exponent`).
- **Check / boot the Simulator**:
  ```bash
  xcrun simctl list devices booted
  # If not booted:
  xcrun simctl boot 60B92CCE-C4AB-4067-8B12-E14A35322B27 && open -a Simulator
  ```
- **Metro server (port `8084` from `/Users/v.zahid/AIWardrobe`)**:
  - Health check: `curl -s http://127.0.0.1:8084/status` (expects `packager-status:running`).
  - If not running, start as a daemon: `cd /Users/v.zahid/AIWardrobe && npx expo start --clear --port 8084`.
  - **Worktree sync rule**: Metro serves `/Users/v.zahid/AIWardrobe` (`main`). When editing in a git worktree (e.g. `integrate_ai_wardrobe_features`), commit changes and fast-forward `main` before reloading:
    `git -C /Users/v.zahid/AIWardrobe merge --ff-only <branch>`
- **Open / reload the app in Expo Go**:
  ```bash
  xcrun simctl openurl 60B92CCE-C4AB-4067-8B12-E14A35322B27 exp://127.0.0.1:8084
  ```
- **Capture & inspect screenshots**:
  ```bash
  xcrun simctl io 60B92CCE-C4AB-4067-8B12-E14A35322B27 screenshot /tmp/sim_check.png
  ```
  Always inspect rendered PNGs visually; never commit temporary screenshots into the repo.
- **Automated UI testing with Maestro** (`/Users/v.zahid/.maestro/bin/maestro`, v2.8+):
  ```bash
  /Users/v.zahid/.maestro/bin/maestro --device 60B92CCE-C4AB-4067-8B12-E14A35322B27 test --test-output-dir /tmp/maestro-out <flow.yaml>
  ```
  - Set `appId: host.exp.Exponent` and open via `openLink: exp://127.0.0.1:8084`.
  - Keep `takeScreenshot:` names relative (e.g. `takeScreenshot: my_shot`); Maestro rejects absolute paths and writes PNGs under `<test-output-dir>/<timestamp>/<flow>/takeScreenshot/`.
  - After `npx expo start --clear`, allow 30–40s (`timeout: 40000`) on the first assertion for cold iOS bundle compilation.
  - Useful `testID`s: `inspoTab`, `stylistMannequinTryOn-0`, `bodyProfileBack`, `bodyProfileSave`, `bodyProfileTryOnBtn`, `outfitSlot-layer`, `outfitSlot-top`, `outfitSlot-bottom`, `outfitSlot-shoes`, `mannequinRenderCompositeBtn`.
  - Auth sessions persist inside the Simulator's Expo Go container — never commit credentials or tokens to the repo.
