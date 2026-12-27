# The 108M caption model without Haiku captions

`mc` (one cooldown, `results/m108`) won the "one cooldown or two" test, but most of its free-text captions were written by Claude Haiku. `mv` trains it
again with V3's captions, four tables (genre, key, tempo, named instruments) and instrument weights: 12,500 steps of 65,536 notes from
`checkpoints/m108/pre_cooldown.pt`. `mvh` is V3's finishing pass on it, 300 steps at 8,192 notes. Both go to the private repo `<user>/s-caption-results`.

| Step | Where | Command |
|---|---|---|
| 1 | laptop | clone + secrets as in `cloud/README.md` "R0", steps 2-3 (the code must be pushed first) |
| 2 | laptop | `cloud/campaigns/s_caption/ship.sh -p PORT root@HOST` |
| 3 | GPU machine | `setup_instance.sh` as in R0, step 5 (a machine that ran `v3_nohaiku` has the data) |
| 4 | GPU machine | `PRICE=<$/h> bash cloud/campaigns/s_caption/run.sh start` (`status`) |

About 3.5 h on an RTX 5090: setup 50 min, `mv` 1 h 50, `mvh` 10 min, evaluation 20 min each (`mc` on 2026-12-23).
