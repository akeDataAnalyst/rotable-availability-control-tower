# **Rotable Availability Control Tower**
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://rotable-availability-control-tower-bsrejbhrdrqen9ukyhggyu.streamlit.app/)

---

## **Description**

An onsite aviation maintenance supply chain analytics and control tower application for monitoring rotable component readiness, unserviceable return ageing, store inventory accuracy, receiving certificate compliance, and forward shortage risk across an airline fleet based in Abu Dhabi (`AUH`). Built around the operational workflows of a **Boeing Supply Chain Specialist (`JR2026529940` - Abu Dhabi Onsite)**, it unifies historical performance diagnostics, 4–8 week shortage forecasting, and prioritized onsite actions in a modular Python pipeline and multi-page Streamlit application.

---

## **Problem**

Onsite airline maintenance teams face recurring material bottlenecks across maintenance checks, rotable repair loops, store rooms, and goods receiving:

* **Check-Season Demand Spikes & Task Delays:** Planned `C_CHECK`, `A_CHECK`, and `LINE` maintenance tasks peak during seasonal check windows (May - June and September–October) and overlap with unscheduled and Aircraft on Ground (`AOG`) defects, causing late task starts and emergency expedites.
* **Slow Rotable Return Loops:** Unserviceable removals stuck in transit or at slow repair lanes (`30+` days open) tie up high-value rotables (`AED`) and constrain serviceable pool availability.
* **Stock Discrepancies & Tied-Up Capital:** System-vs.-physical inventory mismatches (~5% of lines) create phantom stock, while slow-moving spares with zero issues over 180 days lock up working capital.
* **Receiving Certificate Holds:** Shipments arriving with missing airworthiness certificates or physical damage trigger quarantine holds and multi-hour release delays, led by high-exception supplier `SUP-04`.
* **Reactive Shortage Management:** Without a 4-8 week forward view combining scheduled maintenance slots with stochastic defect arrivals and inbound supply, high-risk part shortages surface too late to prevent schedule slips.

---
    
## **Solution**

This project provides an end-to-end analytical workflow and interactive control tower:

* **Deterministic 18-Month MRO Dataset & QA Suite (`src/generator.py`, `src/qa_checks.py`):** Simulates 40 aircraft (`B787-9`, `B787-10`, `B777-300ER`, `B737-8`) and 400 parts across 8 relational tables (`seed=42`), verifying referential integrity, chronological timestamps, and five planted operational patterns (10 problem part families, supplier `SUP-04` certificate gaps, check-season peaks, ~5% stock mismatches, and slow return lanes).
* **KPI Engine & Delay-Cause Pareto (`src/kpis.py`):** Computes task fill rate, AOG event counts and Mean Time to Repair (`MTTR` in hours), expedite share and surcharges (`AED`), exchange stage cycle times and `0-15d` / `16-30d` / `30+d` open ageing buckets, stock accuracy, contract min/max compliance, annualized turns, 180-day dead stock, receiving non-conformance (`NCR`) and fix hours, and an 80/20 delay-cause Pareto ranked by total delay minutes.
* **4–8 Week Shortage Risk Model (`src/risk_model.py`):** Combines projected scheduled check demand and seasonal uplift with Empirical Bayes daily defect rates modeled via a Poisson distribution over `28`, `42`, and `56` day horizons, net of serviceable stock (excluding quarantine) and inbound orders or serviceable returns.
* **Multi-Page Control Tower & Notebooks (`app/`, `notebooks/`):** Offers interactive fleet, criticality, and date-window filtering across five operational views (`Availability`, `Exchange Loop`, `Inventory`, `Receiving Quality`, and `Shortage Watchlist`) paired with three step-by-step analysis notebooks and `pytest` unit tests.

---

## **Tech Stack**

* **Programming & Data Processing:** Python, `pandas`, `NumPy`, `SciPy` (`scipy.stats.poisson`)
* **Interactive Visualization & App:** Streamlit, Plotly (`plotly.graph_objects`, `plotly.express`)
* **Analysis & Testing:** Jupyter Notebook, `pytest`
* **Data Format & Version Control:** CSV relational extracts, Git / GitHub

---

## **Recommendations**

* **Raise Buffers on Top 10 Problem Part Families:** Increase safety stock and contract min/max targets on the 10 high-TAT, high-defect part families in `AUH_MAIN_STORE` and `AUH_LINE_HOLD` (owned by Onsite Supply Chain Specialist and Asset Manager) to cut maintenance delay days while weighing incremental holding costs in `AED`.
* **Escalate Open Rotable Returns Over 30 Days:** Prioritize expediting and status reconciliation on open exchanges aged `30+` days -especially along slow return lanes (`LANE-EU-SLOW`, `LANE-ASIA-SLOW`) - in coordination with repair partners (owned by Onsite Supply Chain Specialist and Repair Partner) to compress turnaround time and free pool units.
* **Enforce Pre-Dispatch Certificate Checks:** Require verified airworthiness release certificates prior to shipment from `SUP-04` (owned by Supplier Management) to reduce missing-certificate rates toward peer norms and prevent quarantine holds.
* **Recount High-Variance Store Lines:** Run targeted cycle counts and system-to-physical adjustments on stores and part lines with the largest quantity and `AED` discrepancies (owned by Customer Stores and Onsite Supply Chain Specialist) to lift stock accuracy and eliminate phantom-stock slips.
* **Pre-Kit 4-Week Scheduled Check Demand:** Stage parts ahead of upcoming `28`-day check slots for elevated-risk watchlist items (owned by Maintenance Planning and PMO) to improve on-time check start fill rates and reduce last-minute expedites.
* **Audit 180-Day Dead Stock:** Review zero-issue inventory older than 180 days by criticality tier (owned by Asset Manager) for fleet redeployment, repair-pool return, or min/max rebalancing to release working capital in `AED`.

---

## **Developed by Aklilu Abera | Supply Chain Data Analyst**
