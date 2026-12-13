# Predictive Maintenance in Cyber-Physical Production: from fixed schedules to condition-based alerts

![Type](https://img.shields.io/badge/type-Concept%20paper%20%2B%20practice%20demo-BE2B31) ![Tools](https://img.shields.io/badge/tools-Python%20%C2%B7%20scikit--learn-6E5E96) ![Year](https://img.shields.io/badge/year-2026-6B7079)

Servicing a welding robot every fixed interval wastes uptime when it is healthy and misses faults when it is not. This project paper outlines how sensors, an AI model and a digital twin can tell an automotive plant when a machine really needs maintenance, and a separate practice demo tests the core idea on public data. Digital Factory & Cyber-Physical Systems module (M.Sc. Industry 4.0 & Management, FOM, 2026).

## Problem
Automotive plants run thousands of robots and automated stations in tightly linked lines, so one breakdown can stop a whole line. Time-based maintenance causes needless stops; reactive repair causes unplanned ones. Predictive maintenance uses live sensor data to forecast failures, but it needs good data (failures are rare), integration with legacy systems, and engineers who trust the alerts.

## Approach
```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#BE2B31','primaryTextColor':'#FFFFFF','primaryBorderColor':'#BE2B31','lineColor':'#868B94','fontFamily':'Helvetica Neue, Arial, sans-serif'}}}%%
flowchart LR
    A[/"2 research<br/>questions"/] --> B[/"Literature<br/>CPPS, twins, AI"/]
    B --> C[/"Framework<br/>6 steps"/]
    C --> D[/"Robot-cell<br/>scenario"/]
    D --> E[/"Benefits and<br/>challenges"/]
    style A fill:#BE2B31,color:#FFFFFF,stroke:#BE2B31
    style B fill:#6B7079,color:#FFFFFF,stroke:#6B7079
    style C fill:#6E5E96,color:#FFFFFF,stroke:#6E5E96
    style D fill:#6E5E96,color:#FFFFFF,stroke:#6E5E96
    style E fill:#BE2B31,color:#FFFFFF,stroke:#BE2B31
```
Literature review plus a conceptual framework, applied to a described scenario: a robotic welding arm in an automotive cell, with the AI-driven schedule set against fixed-interval maintenance.

## Key findings
![Five-layer cyber-physical stack for predictive maintenance: machine with sensors, data collection and features, an LSTM autoencoder model, a digital twin for what-if tests, and a decision layer that raises an alert when remaining useful life falls below a threshold. Data flows up, actions flow down.](docs/figures/cpps-stack.svg)

From the paper:
- **Maintenance moves from the calendar to the machine's condition.** The step from reactive to preventive to predictive maintenance means a machine is serviced only when its data says so.
- **The framework has six steps:** sensor instrumentation, data collection and features, a model trained on healthy behaviour (LSTM autoencoder), a digital twin for what-if tests, threshold-based scheduling in the next production window, and evaluation against a fixed-interval baseline.
- **Data and trust are the bottlenecks.** Rare failures, legacy integration, cybersecurity, skills and acceptance of AI alerts decide whether it works on the shop floor.

From the practice demo:

![Bar chart for the AI4I 2020 synthetic test set. With the same alert budget of 5 percent of test points, a random forest using sensor values flags 74 of 85 failures, mostly heat-dissipation, power and overstrain failures. A rule that only looks at tool wear flags 18 of 85.](demo/outputs/alerts-by-failure-mode.png)

- **Same number of alerts, far more failures found.** When 5 % of test points may get an alert, a random forest on sensor values flags 74 of 85 failures; a tool-wear-only rule, standing in for time-based maintenance, flags 18.
- **The rule still wins on its own failure mode.** The tool-wear rule catches 7 of 13 tool-wear failures, the model only 3. Sensor-based and time-based checks complement each other.
- **Caveat:** AI4I 2020 is synthetic and much cleaner than real plant data (ROC-AUC 0.98 here). Expect weaker numbers on real machines.

## What this is / is not
- **Is:** a project paper with a literature review and a conceptual predictive-maintenance framework for an automotive cyber-physical production system, plus a separate practice demo on a public, synthetic dataset.
- **Is not:** a deployed system or a measured plant result. The robot-cell case in the paper is a described scenario, not a documented factory trial, so no downtime or cost figures from it are shown here. The demo is not an LSTM or a digital twin; it is a small tabular model.
- The full paper is not published here. This repo holds a summary, redrawn figures and the demo code.

> *Practice project on a public dataset. Not part of the university work.* (applies to the demo)

## Tools and methods
- Paper: literature review on CPPS, digital twins and AI-based maintenance; framework design
- Demo: Python, pandas, scikit-learn (random forest with class weights), matplotlib
- Demo method: stratified 75/25 split, failure-mode columns used only to explain results (never as inputs), equal alert budget for both strategies

## Run the demo
1. Download AI4I 2020 from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5HS5C), create `data/raw/` and put `ai4i2020.csv` there (the data is not committed; `data/raw/` is in `.gitignore`).
2. `pip install numpy pandas scikit-learn matplotlib`
3. `python demo/predictive_maintenance_ai4i.py`

It writes `demo/outputs/metrics.json` and the chart. Random seed is fixed, so the numbers above repeat.

## My role
Sole author of the project paper: research questions, literature review and the framework. The practice demo was added later with the help of an AI coding assistant and run end to end to check every number shown; it is not part of the paper. Figures are made for this repo.

## Repo map
```
.
├── README.md
├── LICENSE
├── .gitignore
├── demo/
│   ├── predictive_maintenance_ai4i.py
│   └── outputs/
│       ├── metrics.json
│       └── alerts-by-failure-mode.png
└── docs/
    └── figures/
        └── cpps-stack.svg
```

## Sources
Key papers cited in the project paper:
1. Bampoula, X., Siaterlis, G., Nikolakis, N., & Alexopoulos, K. (2021). A deep learning model for predictive maintenance in cyber-physical production systems using LSTM autoencoders. *Sensors*, 21(3), 972. https://doi.org/10.3390/s21030972
2. Dalzochio, J., et al. (2020). Machine learning and reasoning for predictive maintenance in Industry 4.0: Current status and challenges. *Computers in Industry*, 123, 103298. https://doi.org/10.1016/j.compind.2020.103298
3. van Dinter, R., Tekinerdogan, B., & Catal, C. (2022). Predictive maintenance using digital twins: A systematic literature review. *Information and Software Technology*, 151, 107008. https://doi.org/10.1016/j.infsof.2022.107008
4. Mendi, A. F. (2022). A digital twin case study on automotive production line. *Sensors*, 22(18), 6963. https://doi.org/10.3390/s22186963

Demo data: AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C (CC BY 4.0). Introduced in Matzka, S. (2020), "Explainable Artificial Intelligence for Predictive Maintenance Applications".

Project paper: *AI-Driven Predictive Maintenance in Cyber-Physical Production Systems (Automotive Industry)*. FOM Hochschule, Essen, 2026.

## Licence
Code: MIT. Documents and figures: CC BY 4.0. See [LICENSE](LICENSE).
