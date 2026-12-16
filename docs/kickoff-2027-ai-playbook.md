# Kickoff 2027 AI playbook

Written 2026-12-16 for the BIOCORE kickoff on Saturday 2027-01-09, 12:00 PM ET.

The goal is to turn each thing FIRST releases into a team decision within hours. The decisions are how many cameras and where, what to order and from whom, which mechanisms to prototype, and what to put on the FIRST Choice list.

## 1. What is released, in what form, and when

All times are Eastern. "T0" is the moment the broadcast shows the manual decryption code. FIRST's calendar blocks the broadcast from 12:00 to 1:30 PM, and the code comes at the end of the main section, so plan for T0 between 12:30 and 1:30 PM.

### 1.1 Confirmed for 2027

| Release | Form | When | Source |
|---|---|---|---|
| Kickoff broadcast | YouTube, FIRST Robotics Competition channel | Jan 9, 12:00 PM | [Game and season page][gs] |
| Game manual and Team Update 00 | Encrypted PDFs, downloadable before kickoff. The code unlocks them at T0. | T0 | [2026 kickoff blog][ko26], same process each year |
| Virtual Kit kickoff vouchers, opt-out vouchers | Codes in the FIRST Dashboard, Lead Coach 1 and 2 only | Jan 9, 1:00 PM | [Kit of Parts page][kop] |
| FIRST Choice priority list | Web store at firstchoicebyandymark.com, one round, serpentine draft in random team order | Opens Jan 9, 1:00 PM. Locks Jan 18, 12:00 PM | [Season calendar][cal] |
| FIRST Choice open ordering | First come, first served with leftover credits | Jan 29, 12:00 PM to Apr 21 | [Season calendar][cal] |
| Kickoff Kit replacement parts | Form in the Dashboard, one submission only | Jan 9, 1:00 PM to Jan 16, 12:00 PM | [Kit of Parts page][kop] |
| Official Q&A | frc-qa.firstinspires.org | Opens Jan 13, 12:00 PM | [Season calendar][cal] |
| Scoring element pre-orders ship | AndyMark `am-5901_kop` and `am-5901_partial` | From Jan 11, in order received. The pre-order window closes at kickoff. | [Pre-order blog][pre] |
| Week Zero | | Feb 20 | [Season calendar][cal] |
| Week 1 events | | Mar 3 to Mar 7 | [Season calendar][cal] |

That leaves 6 weeks from kickoff to Week Zero and under 8 weeks to Week 1.

### 1.2 Expected, based on the 2026 release

FIRST has not posted 2027 assets yet. The 2026 Playing Field page is the best guide to the file set. Swap `frc2026` for `frc2027` in these paths and expect small name changes.

| Release | Form in 2026 | 2026 path |
|---|---|---|
| Game manual | One PDF, per-section PDFs, and an HTML version | `firstfrc.blob.core.windows.net/frc2026/Manual/2026GameManual.pdf`, `.../Manual/HTML/2026GameManual.htm` |
| Team updates | One PDF each, plus a combined PDF. Tuesdays and Fridays until the Tuesday before Week 1, then Tuesdays only. Usually posted before 5 PM. | `.../Manual/TeamUpdates/` |
| Field dimension drawings | PDF. This is where exact AprilTag positions are printed. | `.../FieldAssets/2026-field-dimension-dwgs.pdf` |
| Full field drawing package | PDF, split into evergreen and game-specific sets | `.../FieldAssets/2026-field-dwg-complete.pdf` |
| Official field CAD | Onshape document and one STEP file | `.../FieldAssets/FE-2026-rev-rebuilt-playing-field.step` |
| Team-built field elements | Build-instruction PDF, STEP and Onshape link per element, plus one STEP of all of them | `.../FieldAssets/TE-26100-build-instructions.pdf`, `team-test-elements.step` |
| AprilTag images and user guide | PDF | `.../FieldAssets/2026-apriltag-images-user-guide.pdf` |
| Field photos | ZIP | `.../FieldAssets/2026-field-images.zip` |
| Field tour videos, game animation | YouTube | Field tour playlist on the FRC channel |
| Kit checklists | PDF per tote | `.../frc2026/KOP/2026-checklist-black-tote.pdf` |
| Fusion and SOLIDWORKS field and kit CAD | ZIP and vendor page, both unofficial | `.../FieldAssets/2026-autodesk-fusion-files.zip` |

FIRST publishes no standalone tag layout file. The machine-readable layout comes from WPILib.

### 1.3 The tag layout changed format for 2027

This matters more than anything else in this document for tooling. Every tool that reads a 2026 layout needs a change.

- WPILib merged a new field frame on 2026-11-07 ([allwpilib PR 9590][pr9590]). The origin is the center of the field on the floor. +X points at the blue alliance wall, +Y is left when facing +X, +Z is up. The old origin was the blue right corner.
- The 2027 game manual prints tag coordinates in this frame.
- Layouts moved out of `apriltag/.../2026-rebuilt-welded.json`. They are now a `field-tags` list inside one field JSON per game under `fields/src/main/native/resources/org/wpilib/fields/frc/`, next to `field-dimensions` in meters. The official source is a CSV in inches and degrees under `fields/src/generate/resources/org/wpilib/fields/apriltag/` ([fields README][fields]).
- The Java class `AprilTagFieldLayout` is being replaced by `org.wpilib.fields.Field`. I saw this in third-party notes only, so check it against the alpha-8 Javadoc.
- To convert an old pose: `x = L/2 - old_x`, `y = W/2 - old_y`, `heading = old_heading + 180 deg`.
- 2025 and 2026 layouts already exist in the new frame in that repo. Use them to test before kickoff.

In 2026 the WPILib kickoff release carried the game layout on kickoff day. PhotonVision's first build for the 2026 game was a release candidate on Jan 13, three days after kickoff, and the stable build came Jan 22. Plan to generate the layout yourself from the drawings at T0 and not wait on anyone.

### 1.4 Control system facts that affect camera and order decisions

- Systemcore is mandatory. One 4 GB unit comes in the Season Specific Box. A spare is $550, limited to one per team in the first batch.
- Systemcore runs Limelight's vision stack on board. It supports up to four USB cameras, one per USB port, named `limelightsc0` to `limelightsc3` ([SystemcoreTesting LimelightVision.md][llsc]). The four USB 3.0 ports share 5 Gbps and 2 A in the alpha spec sheet.
- The CPU is a Raspberry Pi CM5. An M.2 slot takes a Hailo-8 for neural detection.
- PhotonVision has a 2027 alpha-2 from May 2026 and a rolling Dev build. I found no statement that it runs on Systemcore itself.
- WPILib is at 2027.0.0-alpha-8 (Oct 30). Beta 1 and the kickoff release have no announced dates. CTRE Phoenix 6 is at 26.70.0-alpha-2 and REVLib at 2027.0.0-alpha-9, per third-party reports.
- The 2026 per-item cost cap was $600 fair market value (R301). Motors must be on the manual's motor table. Read both from the 2027 manual before any order. Do not assume they carried over.

### 1.5 Kit and vendor facts

- BIOCORE has one type of scoring element. The holding limit is more than one. The kit carries more pieces than the holding limit. FIRST Choice will not carry extra pieces ([pre-order blog][pre]).
- A full field is 5 times the `am-5901_partial` pack. Pre-orders are not returnable and close at kickoff. **If the team has not pre-ordered a partial pack, decide before Jan 9.** After kickoff, orders queue behind every pre-order.
- The Drive Base is an AndyMark AM14U6. The Black Tote holds KitBot parts.
- Opt-out vouchers are $450 AndyMark for the drive base, and $125 AndyMark plus $125 REV for the Black Tote. They appear Jan 9 at 1:00 PM and expire May 28.
- Virtual Kit vouchers already live include REV $50, Swerve Drive Specialties $25, AutomationDirect $50, Last Anvil $35, a Swyft AprilTag pack for 2027, and an Armabot RS7 encoder.
- In 2025 AndyMark's field cages sold out in about 4 hours and the reef pipe was unavailable for a week and a half. In 2026 WCP said it held field elements in stock and shipped in week 1. Field element kits are the first thing to sell out.

## 2. What the existing repos can do on kickoff day

I surveyed the repos under `/home/aadi/L-Projects` on 2026-12-16. None of them takes a manual, a field model and a tag layout and answers "how many cameras" or "what do we order". Four have parts worth using. The rest need match video and have no job until Week Zero.

| Repo | State today | Kickoff use | Work needed |
|---|---|---|---|
| ScoutThing (this repo) | Grades match video. Every stage needs a 2026 broadcast. | None as a pipeline. `src/scout/field_tags.py` (layout loader, `faces()` test) and `src/scout/camera.py` (pinhole and fisheye projection with a field-of-view cutoff) are the geometry a coverage tool needs. | Copy about 150 lines into the coverage tool. Porting the pipeline to BIOCORE is a Week Zero job, size L. |
| cadsense-v2 | Active, last commit Dec 15. MCP server with `cad_open`, `cad_measure`, `cad_find_parts`, `cad_capture`, `cad_drive_options`. Reads Onshape and STEP. | Measure the field CAD from an agent session. Pull gear, belt and sprocket options for 8 vendors from ReCalc data. | Untested on a field-sized STEP. Open the 2026 field STEP before kickoff. Size S. |
| mechbase, hosted MCP | Works. 36 team binders, Voyage embeddings, incremental ingest, MCP `search` and `fetch` with citation URLs. | Prior art. "Which teams built an intake for a piece like this, and what did they say went wrong?" | None for binders. Do not put the manual in it. See 3.1. |
| visioncheck | v0.2.0, Nov 4. Diagnoses cameras already on a robot over NT4. No placement analysis. | None on day 1. From the first bench mount it tells you which camera disagrees and why. | Bump the PhotonVision schema hashes in `visioncheck/adapters/photonstruct.py:13` when a new PhotonVision ships. Size S. |
| QuestNav | Upstream main, Dec 4. Loads WPILib layout JSON and accepts uploads at `/api/apriltag-field-layouts`. | Load the 2027 layout if the robot carries a Quest. | Check whether upstream reads the new `field-tags` format. If not, export the old `tags`/`field` shape from the layout script. Size S. |
| frc-rag | Half migrated. Binder corpus. A full ingest deletes and rebuilds the database. Its rules path is 5 hardcoded demo rules. | None. | Do not fix it for kickoff. |
| frc-strat, fuel-density-map, fuel-density-rework, chap-cam | Work on 2026 video with 2026 field constants. | None. | Port after there is match video. |
| visioncheck-work | Stale clones. `photonvision-adapter` and `limelight-conflicts` both landed in visioncheck main as PRs 3 and 2. | None. | Safe to delete. |

## 3. From release to decision

Each pipeline names its input, the tool, the output, and the human check. The human check is not optional. An AI answer about a rule or a dimension is a pointer to the source, and someone opens the source before money moves.

### 3.1 Rules Q&A

**Do not build a RAG for the manual.** The 2026 manual is 164 pages, which fits in one model context. Retrieval adds a way to miss the one rule that matters.

1. Input: manual PDF, HTML manual, Team Update 00.
2. `kickoff fetch` decrypts the PDF with the broadcast code and converts it to one markdown file per section. It keeps rule numbers as headings.
3. The files go in a shared Claude project and in a `manual/` folder that Claude Code sessions read whole.
4. Standing instruction: answer only from the manual, quote the rule number and its text, say "the manual does not say" when it does not, and list every rule that bears on the question.
5. Output in the first 30 minutes, each from one prompt:
   - A scoring table with points per action per period, and ranking point conditions.
   - A robot constraints sheet with frame perimeter, height, extension, weight, bumper rules, the cost cap, the motor table, battery and pneumatic limits.
   - A diff of the robot rules against 2026, so veterans read only what changed.
   - An "ambiguous or surprising" list. This becomes the Q&A submission queue for Jan 13.
6. Human check: the rules lead opens every cited rule in the PDF.

For each team update, `kickoff diff-update` converts the new manual, diffs it against the last one by rule number, and posts the changed rules with a note on which team decisions they touch.

### 3.2 Tag layout

1. Input: the field dimension drawings PDF, and the WPILib CSV if it is posted.
2. If WPILib has the 2027 CSV or field JSON, download it. If not, a vision model reads the tag table from the drawings into the CSV shape, with ID, X, Y, Z in inches, Z rotation and Y rotation.
3. `kickoff layout` converts the CSV to the 2027 field JSON, and also writes the old `tags`/`field` shape for tools that still need it.
4. Human check: measure three tags in the Onshape field with cadsense `cad_measure` and compare. Then plot all tags on the field image and look at it. A sign error shows up at once.

### 3.3 Camera count and placement

This is the tool worth building. Nothing in the repos does it, and it turns a two-day argument into a two-hour one.

1. Input: the layout from 3.2, a camera library with horizontal and vertical field of view, resolution and frame rate per camera, a set of candidate mounts, and scoring poses read from the manual and CAD.
2. `kickoff cover` samples robot poses on a grid over the field at 8 headings. For each camera set it computes which tags are in frame, facing the camera, and large enough to detect. Tag size in pixels comes from distance and tag size.
3. Output per camera set: a field heatmap of tags seen, the share of the field with at least one tag and with at least two, and the same numbers at the scoring poses alone. It also outputs a ranked table of sets by count: 1, 2, 3 and 4 cameras.
4. An agent session reads the table with the constraints sheet and writes the recommendation. It must name what the next camera buys, for example "the third camera raises two-tag coverage at scoring poses from 71% to 94%".
5. Occlusion in version 1 is the tag-facing test plus hand-drawn blocking rectangles for tall field elements. Ray casting against the field STEP is version 2. Build it only if version 1 gives a close call.
6. Human check: the vision lead confirms the mounts fit the robot archetype from 3.5. A camera where the intake goes is not a mount.

The hardware question sits on top of the count. Systemcore runs up to four USB cameras on board, so the default for 2027 is USB global-shutter cameras on the controller and no coprocessor. Reasons to leave the default are measured ones: on-board frame rate with N cameras on the bench, USB cable length to the mounts, and whether neural game piece detection needs a Hailo or a Limelight 4. **Measure on-board frame rate with 1, 2, 3 and 4 cameras before kickoff.** That number decides more than the layout does.

### 3.4 Field elements and game pieces

This is the first order of the day, because it sells out first.

1. Input: team-built element PDFs, the vendor field kit pages, and the manual's field section.
2. An agent reads each build-instruction PDF into a cut list and a hardware store list, and totals lumber by size.
3. An agent with a browser checks AndyMark, WCP, REV and Thrifty Bot for field element kits and writes a table of price, stock and ship date.
4. Decision: buy the kit or build from wood, per element. The rule is to buy whatever the robot touches with precision and build the rest.
5. Human check: a mentor places the order. Target is T0 + 60 minutes.

### 3.5 Mechanisms and orders

1. Input: the constraints sheet, the scoring table, the game piece in hand, and field measurements.
2. Strategy first, by humans. The AI supplies the arithmetic. It builds a cycle model from field distances measured in CAD and an assumed drive speed, then gives points per match for each strategy at three skill levels.
3. For each candidate mechanism, an agent queries mechbase for prior art on similar pieces and returns three to five binders with page citations and what each team reported going wrong.
4. For each mechanism on the shortlist, an agent drafts a bill of materials in the order sheet with part, vendor, price, stock, lead time, and the rule that allows it. `cad_drive_options` fills in ratios and part numbers for the drive parts.
5. `kickoff check-order` runs the sheet against the constraints sheet. It flags any item over the cost cap, any motor not on the motor table, and any lead time past the team's own deadline.
6. Output: three order batches. Batch 1 is safe for every archetype and goes out day 1. Batch 2 depends on the archetype and goes out after the day 2 decision. Batch 3 waits on a prototype result.
7. Human check: a mentor approves each batch. The rules lead signs off on every flagged line.

### 3.6 FIRST Choice

The draft is serpentine in random order, so the list order is the whole game. Only the top few lines are likely to arrive.

1. Input: the item list at firstchoicebyandymark.com when it opens at 1:00 PM, and the team's credit balance.
2. An agent scrapes item, credit cost, quantity and limit per team into a sheet, and adds retail price where a retail match exists.
3. Rank by retail dollars per credit, then mark scarcity. Low stock moves an item up. Items every team wants and that are cheap at retail move down.
4. Cross it with the order sheet. Anything on batch 1 or 2 that FIRST Choice carries moves to the top.
5. Human check: Lead Coach 1 or 2 enters the list. Only they have the credentials. Enter a first draft on day 1 and revise until the lock on Jan 18 at noon.

### 3.7 Vendor lead times

An agent with a browser runs the same check once a day from Jan 9 to Jan 18 over the open order sheet, and reports only changes: a part that went out of stock, a ship date that moved, a new product thread on Chief Delphi from REV, WCP, AndyMark, CTRE, Thrifty Bot, SDS or Limelight. Schedule it and read the diff in the morning.

## 4. The timeline

Times are Eastern, with Central in brackets. I assumed Central because `chap-cam` belongs to frc2468. T0 is the decryption code.

### Before the stream

| When | What | Who |
|---|---|---|
| By Jan 2 | Every prep item in section 6 is done. | AI operator |
| Jan 2 or 3 | Dry run. Replay the 2026 kickoff with the 2026 manual, drawings and STEP. Time each step. Fix whatever took longer than its slot. | Everyone |
| Before Jan 9 | Decide on the scoring element pre-order. It closes at kickoff. | Purchasing mentor |
| When FIRST posts them, a few days before | Download the encrypted manual and Team Update 00. | AI operator |
| Jan 9, 11:30 AM (10:30) | Laptops open, the project loaded, vendor tabs open, both Lead Coaches logged into the Dashboard. | Everyone |

### Day 1, Saturday Jan 9

| When | What | Output | Who |
|---|---|---|---|
| T0 | Type the code. Run `kickoff fetch`. | Manual in markdown in the shared project. Field assets downloading. | AI operator |
| T0 to T0+30 min | Everyone reads the game and scoring sections on paper or screen. No AI summaries yet. | A shared first impression. | Everyone |
| T0+10 | Run the four rules prompts from 3.1. | Scoring table, constraints sheet, diff against 2026, ambiguity list. | AI operator, checked by rules lead |
| T0+10 | Start 3.4. Read field element PDFs, check vendor kit stock. | Buy or build table. | Purchasing mentor with an agent |
| T0+20 | Run 3.2. | 2027 layout JSON, checked against three CAD measurements. | Vision lead |
| 1:00 PM (12:00) | Vouchers and FIRST Choice open. Scrape the item list. Open the kit and start the checklist. | FIRST Choice sheet. Missing parts list. | Lead Coach, AI operator |
| T0+60 | **Order field elements and game pieces.** | Order 0 placed. Lumber run started. | Purchasing mentor |
| T0+60 to T0+120 | Run 3.3 on the stock camera sets. Open the field STEP in cadsense and measure every distance the strategy group asks for. | Coverage table for 1 to 4 cameras. Field distance sheet. | Vision lead, CAD lead |
| T0+60 to T0+180 | Strategy session. The AI operator runs the cycle model on request. | Ranked strategies with points per match. | Strategy lead, everyone |
| T0+180 to T0+300 | Mechanism brainstorm. One agent per candidate pulls prior art from mechbase. | Three to five candidates, each with cited prior art. | CAD lead, AI operator |
| Evening | Draft the order sheet. Run `kickoff check-order`. Place batch 1. Enter a first FIRST Choice list. | Batch 1 ordered. Draft list saved. | Purchasing mentor, Lead Coach |

### Day 2, Sunday Jan 10

| When | What | Output | Who |
|---|---|---|---|
| Morning | Read the vendor diff. Start wooden field elements. Prototype with the real game piece. | Prototype notes fed back into the project. | Build team |
| Midday | Pick the archetype. Rerun 3.3 with mounts that fit it. | **Camera decision: count, model, mounts.** | Vision lead, CAD lead |
| Afternoon | Finish batch 2 against the archetype. Run the check. Place it. | Batch 2 ordered, cameras included. | Purchasing mentor |
| Evening | Mount two cameras on a cart or last year's robot. Run visioncheck against printed tags. | First real detection ranges, to compare with the coverage tool's pixel threshold. | Vision lead |

### Days 3 to 10

| When | What |
|---|---|
| Tue Jan 12 | Team Update 01. Run `kickoff diff-update`. Expect the first rule clarifications that undo a clever strategy. |
| Wed Jan 13, noon | Q&A opens. Submit the ambiguity list, most order-blocking question first. Watch for the PhotonVision build for the 2027 game around now. |
| Fri Jan 15 | Team Update 02. Diff. |
| Sat Jan 16, noon | Replacement parts closes. One submission only, so finish the kit checklist first. |
| Mon Jan 18, noon | FIRST Choice list locks. Final revision the night before. |
| Every Tue and Fri after | Diff the update. Re-ask any Q&A answer that touches an order. |
| Fri Jan 29, noon | FIRST Choice open ordering. Spend leftover credits. |

## 5. Who does what

Fill in names. One person can hold two roles, but the AI operator should hold only that one on day 1.

| Role | Job on day 1 | Needs |
|---|---|---|
| AI operator | Runs `kickoff` commands and agent sessions. Posts every output to the shared project. Answers "can the AI check X" in under five minutes or says no. | The prep in section 6. A Claude plan with enough headroom for six parallel sessions. |
| Rules lead | Owns the constraints sheet. Opens every cited rule. Owns the Q&A queue. | A printed robot rules section. |
| Vision lead | Owns the layout and the camera decision. | The coverage tool, the camera library, bench frame rate numbers. |
| CAD lead | Owns field measurements and the mechanism shortlist. | cadsense-v2 with Onshape keys set. |
| Strategy lead | Runs the strategy session. Decides what the robot does not do. | The scoring table. |
| Purchasing mentor | Places every order. Approves each batch. | A card, vendor accounts logged in, the order sheet. |
| Lead Coach 1 or 2 | Dashboard, vouchers, FIRST Choice, replacement parts. Nobody else can see the codes. | To be in the room at 1:00 PM Eastern. |

## 6. What to build before kickoff

Put the scripts in one new repo, `kickoff-kit`, as a Python package run with uv. It has one CLI, `kickoff`. Total is about 6 working days plus the dry run, and there are 24 days.

| # | Item | What it does | Size | Test before kickoff |
|---|---|---|---|---|
| 1 | `kickoff fetch` | Downloads every asset in 1.2 for a given year, decrypts the manual, converts PDF and HTML to markdown by section, writes a manifest with hashes. | S, half a day | Run with `--year 2026`. |
| 2 | `kickoff diff-update` | Diffs two manual versions by rule number. | S, half a day | 2026 TU00 against TU22. |
| 3 | `kickoff layout` | Converts CSV or the old JSON to the 2027 field JSON and back. Plots tags on the field image. | S, half a day | Round-trip the 2026 layout against the converted one in allwpilib. |
| 4 | `kickoff cover` | The coverage tool in 3.3. Lift the geometry from `src/scout/field_tags.py` and `src/scout/camera.py`. | M, 2 to 3 days | Run 2026 with the cameras the team ran in 2026. The heatmap should match where the robot lost tags last season. That is the calibration for the pixel threshold. |
| 5 | Camera library | A YAML file with field of view, resolution, frame rate, price and stock for each camera the team would buy. Fill it from datasheets and bench tests. | S, 2 hours | n/a |
| 6 | On-board vision bench test | Frame rate and latency on Systemcore with 1, 2, 3 and 4 USB cameras. | S, half a day, needs the Systemcore | n/a |
| 7 | Order sheet and `kickoff check-order` | A sheet template and a script that checks cost cap, motor table and lead time against the constraints sheet. | S, half a day | A fake 2026 order with one illegal motor and one $700 part. |
| 8 | FIRST Choice scraper | Item list to a sheet. | S, 2 hours | The site may be empty until 1:00 PM. Build it against the 2026 catalog if it is still up, and expect to fix selectors live. |
| 9 | Prompt file | The prompts in section 7, tested on the 2026 manual. | S, half a day | Compare the 2026 scoring table output against the real one. |
| 10 | cadsense field test | Open the 2026 field STEP, measure five known distances. | S, 1 hour | If it chokes on the file size, fall back to the Onshape document. |
| 11 | visioncheck hash bump | Accept the current PhotonVision Dev schema. | S, 1 hour | Its own e2e suite. |
| 12 | QuestNav layout check | Confirm which layout format upstream reads. | S, 1 hour | Upload the converted 2026 layout. |
| 13 | Vendor watch | A scheduled agent run with the prompt in 7.6. | S, 1 hour | Run it once on a 2026 parts list. |
| 14 | Dry run | Section 4, day 1, against 2026 files, timed. | M, half a day with the team | n/a |

Build item 4 first. It is the only one that cannot be improvised on the day.

**Not now:**

- Porting ScoutThing, frc-strat or the fuel density tools to BIOCORE. They need match video. Start after kickoff and aim at Week Zero on Feb 20.
- A manual RAG, or fixing frc-rag. Whole-document context does the job.
- Ray-cast occlusion against the field STEP. Add it only if version 1 leaves the camera count in doubt.
- Any agent that places orders. Agents fill the sheet. A mentor clicks buy.

## 7. Prompts

Each runs in a session that has the `manual/` folder. Test them on 2026 and keep the tested text in `kickoff-kit/prompts/`.

**7.1 Standing instruction for every rules session**

```
You answer questions about the 2027 FRC game manual in ./manual. Read every file in it before answering.
Answer only from the manual and team updates. For every claim, give the rule number and quote the sentence.
If the manual does not answer the question, say so and say which section you checked.
List every rule that bears on the question, including ones that cut against the obvious answer.
The official Q&A is not in this folder unless a file says so. Do not guess what FIRST intended.
```

**7.2 Constraints sheet**

```
Write constraints.yaml from the robot construction rules. One entry per limit: name, value, unit, rule number, quoted text.
Cover frame perimeter, starting height, extension, weight, bumpers, per-item cost cap, the full motor and actuator table,
battery, pneumatics, the control system, and any rule on cameras, coprocessors, radios or custom circuits.
Mark any limit whose text is ambiguous with ambiguous: true and say why.
```

**7.3 Diff against last year**

```
./manual is 2027 and ./manual-2026 is 2026. Compare the robot construction, inspection and game rules.
List each rule that is new, removed or changed in substance. Ignore renumbering and wording that does not change meaning.
For each, give both rule numbers, both quotes, and one line on what a 2026 team would get wrong by habit.
```

**7.4 Camera recommendation**

```
Read cover/results.csv, constraints.yaml and cameras.yaml. The robot archetype is in archetype.md.
Recommend a camera count, model and mount for each camera. For each added camera, state what it raises,
with the numbers from results.csv. Reject any mount that conflicts with archetype.md and say which part it hits.
Give the total price and the slowest lead time. State what you could not check.
```

**7.5 Order check**

```
Read orders.csv and constraints.yaml. For each line, name the rule that allows the part and quote it.
Flag any line over the cost cap, any motor or actuator not in the table, and any line with no stock or a ship date
after the need-by date. Do not approve a line you could not match to a rule. Output flagged lines first.
```

**7.6 Vendor watch**

```
For each open line in orders.csv, open the vendor page and record price, stock and ship date.
Compare with yesterday's vendor-state.json. Report only what changed. Then check the REV, WCP, AndyMark, CTRE,
Thrifty Bot, SDS and Limelight product threads on Chief Delphi for posts since yesterday and list any new
product or stock notice in one line each with its link.
```

## 8. What can go wrong

- **The AI states a rule that is not in the manual.** The standing instruction and the rules lead's check exist for this. No order over $100 goes out on an unchecked rule answer.
- **The tag table read from the drawing has an error.** Three CAD measurements and the plot catch it. Replace the hand-made layout with the WPILib one when it ships and rerun the coverage.
- **The 2027 asset names differ from the 2026 pattern.** `kickoff fetch` takes a URL list file. Someone edits the list from the Playing Field page by hand at T0.
- **The coverage tool says four cameras are best.** It always will, since more cameras never see fewer tags. Decide on the gain per added camera, and on bench frame rate.
- **Vendor field kits sell out before T0+60.** Build from wood. The cut lists are already made.
- **PhotonVision has no 2027 game build on day 1.** In 2026 the first one came three days after kickoff. On-board Limelight vision takes a custom layout, so start there.
- **A team update changes a rule after an order.** Batch 1 holds only parts that are safe for any archetype, which limits the loss.

## 9. Evidence and gaps

- I read the FIRST game and season page, the season calendar, the Kit of Parts page, the 2026 Playing Field page, the scoring element pre-order blog, the allwpilib `fields/README.md`, PR 9590, and the SystemcoreTesting vision notes.
- Section 1.2 is the 2026 file set. FIRST has posted no 2027 assets.
- Systemcore hardware numbers come from LearnFRC's reading of the alpha spec sheet. Treat them as provisional.
- CTRE and REV version numbers come from third-party pages.
- A subagent read the repos. I did not run any of the tools. The claim that cadsense-v2 can open a field STEP is untested, which is why item 10 exists.
- I do not know the team's roster, budget, or what cameras it owns. Section 5 and the camera library need those.

[gs]: https://www.firstinspires.org/programs/frc/game-and-season
[cal]: https://www.firstinspires.org/resources/library/frc/season-materials?view=calendar
[kop]: https://www.firstinspires.org/resources/library/frc/kit-of-parts
[pf]: https://www.firstinspires.org/resources/library/frc/playing-field
[ko26]: https://community.firstinspires.org/2026-just-a-few-days-until-kickoff
[pre]: https://www.firstinspires.org/community-blog/2026-pre-orders-for-2027-scoring-elements
[pr9590]: https://github.com/wpilibsuite/allwpilib/pull/9590
[fields]: https://github.com/wpilibsuite/allwpilib/blob/main/fields/README.md
[llsc]: https://github.com/wpilibsuite/SystemcoreTesting/blob/main/LimelightVision.md
