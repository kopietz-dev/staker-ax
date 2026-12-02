# Description

Software for stacking and manipulating astro images.
staker-ax - stacking accelerated

### Also as OpenCV does not allow batching (many kernel launches overhead), the next logical step is to write batched functions for cuda 

# Instructions

Instructions coming soon....
A lot things need to be done

# What is done already

- CUDA accelerated:
  - drizzle algoritm
  - bluriness score via gradient power (sobel)
  - finding pixel-accurate shifts using Fourier shift theorem
- still on cpu:
  - refining the cross-correlation peak with newton optimisation method in the Fourier domain

# License

Copyright (C) 2026 kopietz-dev
SPDX-License-Identifier: GPL-3.0-or-later

---

#### ten program robi CUDA na GPU
