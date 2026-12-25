Customs Under-Invoicing Detector

A prototype that flags import declarations whose declared price looks too low, and gives a plain-language reason for every flag.

Problem

Under-invoicing means declaring a lower price than was actually paid for imported goods. It reduces the customs duty and VAT collected, and it is one of the main ways countries lose trade-tax revenue. Customs officers cannot inspect every shipment, so the question is how to choose which ones to check, while treating honest importers fairly.

Approach
Reference prices. A normal unit price (per kg) and spread for each product and origin. The values in reference_prices.csv are placeholders and will be replaced with unit prices derived from UN Comtrade data.
Synthetic declarations. generate_data.py creates 24 months of declarations with known labels. A share of them are under-invoiced (price cut of 30-70% by default). A small group of fraud-prone importers does most of the cheating.
Four detectors, evaluated on later months than the ones used for training:
a simple rule (price below 60% of the reference median)
a z-score rule (price far below the normal spread)
a gradient boosting model using price features only
a gradient boosting model that also uses the importer's past pricing behaviour
Evaluation. Catch rate, false alarms, catch rate when only 5% of shipments can be inspected (with 95% bootstrap ranges), and a fairness check of how often honest importers of different sizes are wrongly flagged.
Explanations. Each flag comes with the declared price, the normal range and the size of the gap.
Quick start

Google Colab: open customs_colab.ipynb, upload generate_data.py, evaluate.py and reference_prices.csv when prompted, and run the cells in order.

Locally:

pip install -r requirements.txt
python generate_data.py
python evaluate.py

Useful options:

python generate_data.py --fraud-rate 0.02 --cut-min 0.1 --cut-max 0.3 --prone-boost 20
python evaluate.py --budget 0.03 --train-until 18
Outputs (written to data/)
File	Content
results.csv	Main comparison of the four detectors
fairness.csv	Honest declarations wrongly flagged, by importer size
flagged_examples.csv	Flagged shipments with reasons
recall_vs_budget.png	Fraud caught against inspection effort
Repository structure
File	Purpose
generate_data.py	Synthetic declaration generator
evaluate.py	Detectors, evaluation, fairness check, reasons, plot
reference_prices.csv	Reference unit prices by product and origin (placeholders)
customs_colab.ipynb	Notebook runner for Google Colab
requirements.txt	Python dependencies
Preliminary results (synthetic data)
With 5% of shipments inspected, all four detectors catch roughly two thirds of the under-invoiced declarations, and their 95% ranges overlap.
Price cuts of about 30% fall inside normal price variation, so price alone cannot separate them from honest declarations without raising false alarms.
Importer history only improves detection when fraud is concentrated in a few importers. With no concentration it adds nothing; with strong concentration it raised the catch rate at 5% inspection from about 68% to 74%.

These results depend entirely on the assumptions in generate_data.py and use placeholder prices. They are not evidence about real customs fraud.

Limitations
No real customs data is used. Real validation requires access to declaration records through an institutional agreement.
Public trade data is coarse, so real reference ranges for broad product groups will be wider than the placeholders.
The system is meant to recommend inspections to officers, never to penalise traders automatically.
Roadmap
Replace placeholder prices with unit prices from UN Comtrade
Learning with very few labelled fraud examples
Fairness to honest importers: reasons, appeal route, error rates by group
Invoice checks with OCR (duplicate numbers, mismatches with declarations)
Network analysis to find groups of connected suspicious importers
Simulation of a pre-payment price check
Low-cost physical verification station (weight and camera) as a prototype
