# Data

* **Source:** National Payments Corporation of India (NPCI), UPI product statistics, monthly number of banks live,
  volume (million) and value (Rs crore): https://www.npci.org.in/what-we-do/upi/product-statistics
* **Accessed:** 2 November 2026 (eleven yearly workbooks, FY2016-17 to FY2026-27, April 2016 - October 2026).
* **Licence:** NPCI states no reuse licence on that page, and the India Data Portal copy of the same dataset lists
  "No License Provided". The figures are public aggregate statistics (no personal data). They are used here for
  non-commercial academic work with attribution to NPCI. `raw/` holds the unmodified workbooks only so that
  `prepare_data.py` can be reproduced; check NPCI's terms before reusing them for anything else.
* `raw/` has 11 workbooks. The download also contained a byte-identical duplicate of the 2018-19 file
  (`... (1).xlsx`); it was left out because `prepare_data.py` would otherwise see duplicate months.
* `upi_monthly_cleaned.csv`: output of `prepare_data.py` (127 rows, numbers converted from text, no value changed).
