# Handover: driving games (`racer`), skill `harness/drive.py`

Goal: 600-second runs count. Target for `racer` is 50,000 in 600 seconds (top speed without a single loss would be about 71,000).

## Scores really measured in the lab

| Code | Seed | Seconds | Score |
|---|---|---|---|
| before (class `Race`) | 10 | 60 | 1,644 |
| before | 11 | 60 | 1,524 |
| before | 12 | 60 | 2,652 |
| before | 10 | 600 | 11,998 |
| commit bd41d01 | 11 | 60 | 4,923 |
| commit bd41d01 | 10 | 600 | **55,184** |

The commit after bd41d01 (the one with this file) has **not been played in the lab yet**. In the offline copy it looks as good or better,
but that is one short drive for each case, so first confirm it: seeds 10 and 11, 600 seconds. If it is worse, go back to bd41d01's `drive.py`.
Reply times in those runs (256 ms median) mean nothing: the computer was about 12 times overbooked. Processor time a reply was 40 to 55 ms under
that load, also at 1600 by 1000. Measure it again on an idle computer; the limit is 60 ms.

## Where the old skill lost its time

It steered as if the middle of the *page* were the car. The game sits to the right of a settings panel, so it drove into the trees at the
right, over and over. It also had no idea of bends or other cars.

## How it works now (all of it is learned from the picture)

- `panel`: the part of the page that moves. `myself`: the patch low in the middle that stays put; if it slides, it is followed by matching.
- `find` + `trace`: once the camera is known (half-width of the road at the bottom row, and how fast it shrinks), try every place, bend and hill and keep
  what explains the picture best, then follow both edges upwards. Half-width gives distance, whatever the hills do.
- `shape`: place across the road (`u`, -1 to 1) and bend at six distances. Very accurate: median error 0.01 to 0.02.
- `obstacles`: what is neither road, nor the usual colours of kerb and ground, and stands up. `follow`: a small Kalman filter; each car keeps its own speed.
- `speed`: a belief over our own speed from the stripes sliding by, cars ahead and things beside the road. Stripes repeat, so half the true speed looks the same.
- `learn`: how strongly steering and bends move us. `plan`/`decide`: cheapest way through the next 2.4 seconds, with gas, rolling or braking.
- `pedals`: reads gas, brake and steering keys from differently worded briefs.
- A road seen from above (`flat`) uses the same code with distance measured along the picture.

## Half done

- **Roads from above**: straight road with traffic 0.88 of top speed, winding road 0.70 (one crash in 40 s each, offline). Only tested on my own toy.
- **Top-down circuits where the car turns and drives round the screen**: not started. It needs its own mode (find the car and its heading, follow the
  road's middle ahead). Nothing decides between the two yet.
- **Mouse steering**: `pedals` returns no keys for such a brief, and the skill then does nothing useful.
- 60-second runs on seeds 12 and up were never played with the new code.

## Tried, don't repeat

- Taking the anchor for the road from single rows, or following edges with no camera model: trucks and trees on the edge pull it off.
- Own speed from the feet of roadside things alone: rows of identical trees look as if they stand still.
- Learning steering and bend strength quickly: errors in one end up in the other, and the car overshoots. Slow learning around a sensible start is right.
- Shaving thin things off with an erosion filter: it also eats cars. The majority filter keeps their edges.
- Off the road, planning is useless: just steer back (`decide` does that above 0.97).

## Offline tools (`lab/dev/drive/`)

`sim.py` redraws and simulates a pseudo-3D racer in Python, close to the real one (needs the game's pictures: `python games/fetch.py`). Seeds there are its own.
Looks: `base`, `fast` (small, quickest), `full`, `sand` (1600 by 1000), `night`.

- `sim.py 5 60 fast`: distance a minute, crashes, time off the road
- `truth.py 5 fast 45 out.jpg`: errors in place, speed, bend and cars against the truth, with pictures of mistakes
- `crash.py 5 40 fast out.jpg`: the six pictures before each crash, seen against true. **The most useful one**
- `det.py 21 36`: car detection by distance (writes `d.jpg`)
- `cheat.py O 21,5 45`: give it the truth for V speed, O cars, K bends, T steering, to see what is worth improving
- `plansim.py 1,2 60 1`: the planner alone, no pictures, very fast. Last number is the noise
- `top.py 2 40 60 1`: road from above (seed, seconds, bend, crash ends the run)
- `pedals.py`: keys read from sample briefs

Offline numbers, distance a minute: planner alone with noisy truth about 6,500 and no car crashes; whole skill 5,000 to 6,000 depending on the seed. So what is
left to gain is in seeing, not planning. One 45-second drive varies by about 700, so compare on at least four seeds.

## Next steps, in order

1. Play 600 seconds on seeds 10 and 11, and 60 on 12 to 15, with this commit. Check reply times.
2. Own speed: it still locks to half the true speed for a second or two at times, and after a crash. That causes most remaining crashes, since steering strength
   and bends depend on it.
3. Cars: two side by side merge into one; cars at the road's edge are found late. A gap between two cars that is only just wide enough is
   taken at full speed: easing off should win there.
4. Find our own car sooner when the road is seen from above (it holds still up to 8 seconds waiting for that).
5. Circuits from above, then mouse steering.
