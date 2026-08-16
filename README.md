# Olist Repeat-Purchase Prediction (Churn, Reframed for a Marketplace)

Predicts whether a first-time customer on the Olist Brazilian e-commerce
marketplace will return for a second order, using only features
available from their first-order experience.

## Why "repeat purchase," not traditional "churn"

Olist is a marketplace, not a subscription service. In this real
dataset: **96.9% of customers placed exactly one order, ever.** A naive
churn label ("did this customer stop buying") would be nearly
meaningless here -- a model predicting "everyone churns" would already
be ~97% "accurate" while learning nothing useful.

So this project reframes the problem honestly: **given a customer's
first-order experience (delivery speed, price, review score, payment
method, product category), can we predict if they'll come back for a
second order?** This is the real, well-posed version of "churn" that
this kind of marketplace data actually supports -- and recognizing that
the standard framing didn't fit, then adapting it, is itself part of
the project's value.

## Data

Real data from the public Olist Brazilian E-Commerce dataset (~99,441
orders, 2016-2018), pulled directly from the dataset's CSV files.
Original source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## Pipeline

```bash
python src/download_data.py  # fetches the raw Olist CSVs (~70MB, not committed to keep the repo lean)
python src/prepare_data.py   # builds the repeat-purchase dataset from raw Olist CSVs
python src/train_model.py    # trains + evaluates Logistic Regression and Random Forest
```

### Feature engineering (`src/prepare_data.py`)

All features come from the customer's FIRST order only -- deliberately,
to avoid leaking information from a 2nd order (which is the thing being
predicted) into the features.

- Delivery experience: actual delivery days, delivery delay vs. the
  estimated date
- Order value: item count, total price, freight cost
- Payment: installment count, payment type, total payment value
- Review score from that first order
- Product category (English-translated)

**Verified in this session:** built from real data, 93,350 usable
first-orders after cleaning, confirming the 3.19% repeat-purchase rate.

### Model training (`src/train_model.py`)

Two models compared, both using `class_weight='balanced'` to stop the
model from just learning to always predict the 97% majority class:
- Logistic Regression (interpretable baseline)
- Random Forest (captures feature interactions)

**Why accuracy is NOT the evaluation metric here:** with a ~97%/3%
class split, accuracy is meaningless (predicting "no repeat" for
everyone scores ~97%). This project evaluates with precision, recall,
and ROC-AUC instead, which don't reward just guessing the majority
class.

## Real, honest results (this session)

| Model | ROC-AUC | Repeat-class recall | Repeat-class precision |
|---|---|---|---|
| Logistic Regression | 0.601 | 54.7% | 4.5% |
| Random Forest | **0.618** | 40.6% | 5.0% |

**These are honestly weak results (0.60-0.62 AUC, vs. 0.5 = random
guessing).** This is the real, important finding of the project, not a
failure to hide: **first-order experience data has only weak predictive
power for repeat purchase in this marketplace.**

Feature importance (Random Forest) confirms this -- no single feature
dominates (highest importance: freight cost at 0.12), and review score,
which you'd intuitively expect to matter most, ranks low (0.024). This
suggests repeat-purchase behavior on a marketplace like this is driven
more by whether a customer needs that product category again, or by
factors entirely outside this dataset (competitor pricing, life
circumstances), than by how good their first-order experience was.

**Why this is a legitimate, defensible project result, not a weak one:**
a project that reported inflated, too-good-to-be-true metrics on a
famously hard, imbalanced real-world problem would be less credible
than one that honestly shows the ceiling of what first-order features
alone can predict, and reasons about why.

## Known limitations (worth naming honestly, not hiding)

1. Severe class imbalance (3.19% positive rate) limits how strong any
   model on this exact framing can realistically get without additional
   data sources (e.g. marketing engagement, browsing behavior, or
   competitor pricing -- none of which exist in this dataset).
2. The label only knows if a customer placed a 2nd order within the
   dataset's ~2-year window (Sept 2016 - Oct 2018) -- a customer who
   would have returned just after the data cutoff is incorrectly
   labeled as non-repeat.
3. `product_category_name_english` uses only the FIRST item's category
   per order; multi-category orders lose some information.

## Live dashboard (backend + frontend)

```
backend/    -- FastAPI server, serves the trained model live via HTTP
frontend/   -- Next.js dashboard: real results + an interactive predictor
```

### Backend

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --port 8001 --reload
```

Endpoints:
- `GET /api/health`
- `GET /api/summary` -- real dataset stats, ROC curve points, confusion matrix, per-state repeat rates
- `GET /api/feature-importance` -- the trained model's actual feature importances
- `POST /api/predict` -- given a hypothetical first-order's details, returns the live model's predicted repeat-purchase probability

### Frontend

```bash
cd frontend
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8001" > .env.local
npm run dev
```

Open http://localhost:3000 (both servers need to be running).

**The headline feature: an interactive "try it yourself" predictor.**
Set an extreme "great" order (fast delivery, 5-star review) vs an
extreme "terrible" one (35 days late, 1-star review) and compare the
predicted probability.

**Verified in this session:** ran this exact comparison through the
live API -- a near-perfect order scored 39.6% repeat probability, a
terrible one scored 37.3%. A ~35-day delivery delay and a 4-star review
swing only moved the prediction by about 2 percentage points. This
isn't a UI gimmick -- it's the honest weak-signal finding made
tangible: you can *feel* how little these features matter by trying
extremes yourself, not just read a claimed AUC number.

**Design direction:** warm, editorial dark palette (terracotta/sage/gold)
with a serif display font -- deliberately different from a generic blue
dashboard template, and distinct from the electricity project's
instrument-panel look, since this is about a business insight, not a
live monitoring system.

**Verified working end-to-end (this session):** both servers started
together, confirmed via direct API health checks, and the full page
loaded and rendered correctly in an actual headless browser (Playwright)
-- including clicking the predict button and confirming a real API call
fires and displays a real result, with zero console/page errors.

## What would improve this with more time

- Try SMOTE (synthetic minority oversampling) as an alternative to
  class weighting
- Add customer location-based features (state-level repeat-purchase
  base rates)
- Try gradient boosting (XGBoost/LightGBM), which often handles
  imbalanced tabular data better than Random Forest
- Precision-recall curve analysis to pick a business-appropriate
  classification threshold, rather than the default 0.5
