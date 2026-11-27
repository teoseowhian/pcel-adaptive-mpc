# Data

The BMS trend data used in the paper are **not** included in this repository. They are available from the corresponding author on reasonable request, with the permission of Ngee Ann Polytechnic.

To reproduce the results, place the two files below in `work/` (the notebook reads them from its working directory):

- `MPC V7 Training Data.xlsx` (fit and tune blocks)
- `MPC Testing Raw Data Full (2).xlsx` (test days)

Each record holds the 7 AHU sensor inputs and the PMV label at 5-minute resolution.
