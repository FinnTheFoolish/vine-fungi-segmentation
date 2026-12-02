# Integrity checks

| id | check | severity | status | checked | failed | blocks_gate | decision | note | failing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I1 | Archive and extraction | error | PASS | 2649 | 0 | no |  |  |  |
| I2 | Files decode | error | PASS | 2648 | 0 | no |  |  |  |
| I3 | Image/mask pairing | error | PASS | 1324 | 0 | no |  |  |  |
| I4 | Image and mask sizes match | error | PASS | 1324 | 0 | no |  |  |  |
| I5 | Masks strictly binary (0/255) | error | FAIL | 1324 | 430 | no | Provisional until authors reply: files unchanged; foreground is > 127 in every colour channel, so greyscale synthetic masks are thresholded and stray green pixels are background. | 427 with more than 2 values, 3 with other problems (unequal channels, transparency, unexpected values) | original_m1/M1_3_40x; real_fungi/295; real_fungi/406; synthetic/0; synthetic/1 (+425 more) |
| I6 | No-fungi masks empty | error | PASS | 312 | 0 | no |  |  |  |
| I7 | Synthetic images 256x256 RGB | error | PASS | 427 | 0 | no |  |  |  |
| I8 | Duplicates share one mask | error | PASS | 1324 | 0 | no |  |  |  |
| I9 | Counts match paper and UCI | warn | FAIL | 6 | 2 | no |  |  | B1: expected 247, found 0; C: expected 128, found 0 |
| I10 | Grouping ids present | warn | FAIL | 1308 | 427 | no |  | 881/1308 covered; 16 originals (paper: 15 acquisitions) | synthetic/0; synthetic/1; synthetic/10; synthetic/100; synthetic/101 (+422 more) |
| I11 | No unexpected empty or full masks | warn | FAIL | 1324 | 11 | no |  |  | real_fungi/134; real_fungi/186; real_fungi/223; real_fungi/273; real_fungi/356 (+6 more) |
| I12 | Image not in both fungi and no-fungi folders | error | FAIL | 1324 | 13 | no | Keep all 13 files; trust the masks (all empty); do not use the folder name as an image-level label. | 5 images | real_fungi/456; real_no_fungi/173; real_fungi/134; real_no_fungi/2; real_no_fungi/223 (+8 more) |
| I13 | All files classified | warn | PASS | 2649 | 0 | no |  |  |  |
| I14 | No exact duplicate images | warn | FAIL | 1324 | 474 | no |  | 159 groups, 1009 unique images | real_fungi/101; real_fungi/132; real_fungi/333; real_fungi/351; real_fungi/364 (+469 more) |
| I15 | Tile masks agree with original masks | warn | FAIL | 881 | 7 | no |  |  | real_fungi/10; real_fungi/108; real_fungi/222; real_fungi/331; real_fungi/382 (+2 more) |
