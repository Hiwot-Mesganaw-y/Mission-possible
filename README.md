# Customs under-invoicing detector (v2)

Goal: tell, for each import declaration, whether the declared price is believable, and explain why.

## Run it

**In Google Colab (recommended):** upload `customs_colab.ipynb` to Colab, run the cells top to bottom, and upload `generate_data.py`, `evaluate.py` and `reference_prices.csv` when the first cell asks.

**On your own computer:**

```
pip install -r requirements.txt
python generate_data.py
python evaluate.py
```

## What changed from v1

| Change | Why |
|---|---|
| 24 months of data, train on months 1-18, **test on months 19-24** | Real systems must catch fraud in the future, not in data they already saw |
| Importer history feature (average past price z-score, earlier months only, no labels) | Lets the model use behaviour, not just one price |
| Some importers file most declarations, some are fraud-prone | More realistic, and makes history meaningful |
| 95% confidence ranges on catch rate | Shows which differences are real and which are noise |
| Fairness table: honest traders wrongly flagged by importer size | Starts Phase 3 early |
| Plain-language reason for every flag (`data/flagged_examples.csv`) | Officers need reasons, not just scores |
| Graph of fraud caught vs inspection effort (`data/recall_vs_budget.png`) | One picture for your report |
| Colab notebook | Runs everything without installing anything |

## Files

| File | Purpose |
|---|---|
| `customs_colab.ipynb` | Colab runner with an experiment cell |
| `generate_data.py` | Makes fake declarations with known labels |
| `evaluate.py` | Four detectors, honest metrics, fairness table, reasons, graph |
| `reference_prices.csv` | Normal price per kg by product and origin. **Placeholder numbers until you replace them.** |
| `requirements.txt` | Python libraries |

## What I found when I tested it (placeholder prices, fake data)

- All four detectors catch roughly two thirds of the under-invoiced declarations when officers can inspect 5% of shipments. Their 95% ranges overlap, so **no detector is clearly better** on price alone.
- Many fraud cases have only a 30% price cut, which sits inside normal price variation. No price-only method can catch those without also flagging honest traders.
- **Importer history only helps when fraud is concentrated in a few importers.** With `--prone-boost 1` it gave no benefit. With `--prone-boost 20` it raised the catch rate at 5% inspection from about 68% to 74%.
- False alarms were similar across small, medium and large importers in these runs. Re-check this on real data.

These findings depend entirely on the assumptions in `generate_data.py`. They are not evidence about real customs fraud.

## Your tasks

**This week**
- [ ] Run everything and read each table. Can you explain every column?
- [ ] In Colab, run the experiment cell. Write 3 sentences on why history helps only when fraud is concentrated.
- [ ] Try small price cuts: `python generate_data.py --cut-min 0.1 --cut-max 0.3`. What happens to every detector?
- [ ] Try `--fraud-rate 0.01`. Does the model still work when fraud is rare?

**Next 2-3 weeks**
- [ ] Make a free UN Comtrade account and read its current access rules.
- [ ] Download Ethiopia's imports for one uniform product sold by weight (sugar, rice, cement, vegetable oil, wheat flour).
- [ ] Compute unit prices (value / quantity) by year and origin.
- [ ] Replace the placeholder numbers in `reference_prices.csv`. Set `log_sd` from the spread of the real prices.
- [ ] Re-run and compare with the placeholder results.

**Before you move to Phase 2**
- [ ] Put the project on GitHub and write your first weekly log entry.
- [ ] Find a lecturer who might supervise you.

## Honest limits

- Fake data proves a method works under your assumptions, not that it catches real fraud.
- Public trade data is coarse, so real reference ranges will be wider than the placeholders.
- Real validation needs real customs data, which needs a supervisor and a formal agreement.
- Flags are recommendations for officers. They must never be automatic penalties.

## Weekly log (copy this block each week)

```
Week of:
What I did:
What worked:
What failed or confused me:
Question for my supervisor / Claude:
Next week:
```
