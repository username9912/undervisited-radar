# Undervisited Radar: rank the next breakout

![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/username9912/undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/username9912/undervisited-radar/reward.svg)

An entry in the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (Python standard library only) reads one snapshot of game records
from `/input/<id>.in` and writes a ranked list of at most 10 eligible game ids
to `/output/<id>.out`: the games under 25,000 visits most likely to pass
100,000 visits within 30 days.

The ranker scores each eligible game from its 14 daily visit counts (recent
growth, momentum persistence, spike decay), its favorite share and session
length as staying-power signals, and a platform-wide drift estimate that
detects quiet, normal, viral, and empty weeks. An empty week returns an empty
list. The program is deterministic and runs in well under the 2 second cap.
