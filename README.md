# nn-litmus

**How much margin must a proof leave so that an alarm survives the chip?**

A verifier proves a property of a neural network in exact arithmetic. The chip that runs the network rounds, and it adds numbers in an order that nobody writes down. This repository measures what that does to proved properties of a public benchmark: the anomaly detectors for distillation columns of Lutz et al. [1].

A litmus test of a processor is a small program that is run many times while every outcome is compared with the formal model. Here the small program is a network with a proved property, and the model is exact arithmetic.

## First look, 31 December 2026

Machine: Apple M4, macOS 27.3.1, Python 3.13.7, numpy 2.5.1 (accelerate), Apple clang version 21.0.0 (clang-2100.5.3.3).

A network reads 50 readings of four sensors and raises the alarm when its second output is not smaller than its first. The margin is the difference. A property says: if the readings break a law of the column, for example with a pressure that is not above zero, the network raises the alarm. The benchmark holds 140 different property files, one series for each way of scaling the data, and 7 networks that use one of these scalings with four sensors. That gives 245 cases.

| status | cases | how it was found |
|---|---:|---|
| holds trivially | 49 | no reading in the region breaks the law of the column |
| refuted | 127 | a random reading breaks the law and the network raises no alarm |
| proved | 49 | backward bound propagation [2] gives a margin above zero for the whole region |
| open | 20 | neither |

I then ran the 49 proved cases on 7611 readings, in ways that differ only in the number format and in how the products are added. The change is measured against double precision.

| way of computing | largest change of the margin | proofs with less margin | alarms lost |
|---|---:|---:|---:|
| single, 8 lanes | 1.4e-05 | 0 | 0 |
| half, one by one | 0.24 | 1 | 0 |
| half, one by one, fused | 0.2 | 1 | 0 |
| half, 8 lanes, fused | 0.1 | 0 | 0 |
| half, 32 lanes, fused | 0.075 | 0 | 0 |
| half, tree | 0.11 | 1 | 1 |
| half, sums in single | 0.031 | 0 | 0 |
| single, numpy, all together | 3.2e-05 | 0 | 0 |
| single, numpy, one at a time | 1e-05 | 0 | 0 |

**Single precision** leaves every proof far more room than it needs.

**Half precision** does not. The smallest proved margin of the benchmark belongs to `reactorLevelNonNegativityAnomalyABSMAX_smallEps` with the network `experimentABSMAX_4meas_LR1e-2`. There the answer depends on the way of adding:

| way of computing | margin | |
|---|---:|---|
| exact rational arithmetic | +0.008675 | alarm |
| double | +0.008675 | alarm |
| single, 8 lanes | +0.008676 | alarm |
| half, one by one | +0.033447 | alarm |
| half, one by one, fused | +0.032837 | alarm |
| half, 8 lanes, fused | +0.002197 | alarm |
| half, 32 lanes, fused | +0.016357 | alarm |
| half, tree | -0.011475 | **no alarm** |
| half, sums in single | +0.006592 | alarm |
| single, numpy, all together | +0.008677 | alarm |
| single, numpy, one at a time | +0.008677 | alarm |

**The same library in the same format** gives different last digits when a reading is computed alone and when it is computed together with others: 7393 of 7611 margins differ, by at most 3.4e-05.

## What this does not show

- The bounds are computed in double precision without rounding outwards. Their rounding error is many orders of magnitude below the smallest proved margin, but I have not bounded it formally.
- The readings are random points of the regions, half of them corners. They are not readings of a real column.
- The six ways in half precision stand for what a chip may do. No GPU, no neural accelerator and no 8-bit format has been measured yet.
- The case that loses its alarm is a region with a single reading.
- Which network belongs to which property file is read from the scaling in the file names.

## Run it

Python 3.9 or later with numpy, and a C compiler for a processor with half-precision instructions (Apple silicon, or Arm with fp16, or x86 with AVX512-FP16).

```
git clone https://github.com/simonlutz-tudortmund/Benchmark-Suite-for-Verifying-Neural-Anomaly-Detectors-in-Distillation-Processes bench
python3 check.py bench results
```

The run is deterministic up to the library lines: the eight ways in `ways.c` fix the format and the order of every operation, so every processor gives the same bits. Their fingerprint is `a7f126c40ddb9e47`.

## Files

- `check.py` reads the networks and the properties, samples, proves, compares.
- `ways.c` computes one network in eight ways.
- `results/properties.csv` has the status of every case.
- `results/proved.csv` has every proved case in every way.
- `results/margins.csv.gz` has the margin of every reading in every way.

## Notes on the benchmark files

I used commit `dfd6fa6` as it is.

- In ten files of the series without scaling (`*UN*`), half of the clauses miss their two closing brackets, so a strict SMT-LIB reader rejects the file. The meaning is clear, and `check.py` reads them.
- In 16 files about the level in the still, the upper limit of every sensor equals its lower limit, so the region is a single reading.
- The five files `MinMax_pressure_positivity*` have the same content as `pressurePositivity*MINMAX*`. I counted them once.

## References

1. S. Lutz, J. Arweiler, A. Muraleedharan and others, D. Neider: A Benchmark Suite for Verifying Neural Anomaly Detectors in Distillation Processes. ECML PKDD 2024 workshops, Springer 2026, pages 290 to 306.
2. H. Zhang, T.-W. Weng, P.-Y. Chen, C.-J. Hsieh, L. Daniel: Efficient Neural Network Robustness Certification with General Activation Functions. NeurIPS 2018.
3. A. Szász, B. Bánhelyi, M. Jelasity: No Soundness in the Real World: On the Challenges of the Verification of Deployed Neural Networks. ICML 2025.
4. F. Abu Zaid, D. Neider, M. Yalçıner: VeriFlow: Modeling Distributions for Neural Network Verification. AAAI 2026.

Nayan Pandit, IIT Patna. MIT licence. The benchmark is the work of its authors and is not copied here.
